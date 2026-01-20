# Twitter/X "For You" Recommendation Algorithm - Complete Analysis

## Executive Summary

This document provides a comprehensive technical analysis of the X/Twitter recommendation algorithm codebase. The system combines in-network content (from followed accounts) with out-of-network content (ML-discovered) and ranks everything using a **Grok-based transformer model**.

**Key Innovation**: No hand-engineered features - the transformer learns relevance entirely from user engagement sequences.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                    FOR YOU FEED REQUEST                                     │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
                                               │
                                               ▼
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                         HOME MIXER                                          │
│                                    (Orchestration Layer)                                    │
│                                                                                             │
│   1. Query Hydration → 2. Sources → 3. Hydration → 4. Filters → 5. Scorers → 6. Selection │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### Components

| Component | Language | Purpose | Key Files |
|-----------|----------|---------|-----------|
| **Home Mixer** | Rust | Pipeline orchestration | `home-mixer/server.rs`, `phoenix_candidate_pipeline.rs` |
| **Thunder** | Rust | In-memory post store for followed accounts | `thunder/thunder_service.rs` |
| **Phoenix** | Python/JAX | ML models (retrieval + ranking) | `phoenix/grok.py`, `recsys_model.py` |
| **Candidate Pipeline** | Rust | Reusable pipeline framework | `candidate-pipeline/candidate_pipeline.rs` |

---

## Real-World Example: What Happens When You Open Twitter

### Scenario
User **@alice** with:
- 500 followed accounts (tech journalists, AI researchers, friends)
- 128 recent engagements (likes, replies, retweets)
- Muted keywords: "giveaway", "drop your wallet"
- Blocked accounts: spam bots

---

### STAGE 1: Query Hydration

**File**: `home-mixer/query_hydrators/user_action_seq_query_hydrator.rs:46-60`

The system builds your user profile:

```rust
// Fetch user's engagement history (last 128 actions)
let uas_thrift = self.uas_fetcher.get_by_user_id(query.user_id).await?;

// Aggregate into ML-ready format
let aggregated_uas = self.aggregate_user_action_sequence(user_id, uas_thrift)?;
```

**Output**: User embedding containing:
- User hash embeddings
- 128 most recent engagements (liked, replied, retweeted posts)
- Following list, blocked/muted users, muted keywords

---

### STAGE 2: Candidate Sourcing (Parallel)

#### Source A: Thunder (In-Network)
**File**: `home-mixer/sources/thunder_source.rs:19-73`

```rust
// Get posts from followed accounts
let request = GetInNetworkPostsRequest {
    user_id: query.user_id,
    following_user_ids: following_list,
    max_results: THUNDER_MAX_RESULTS,  // ~500
    ...
};
let response = client.get_in_network_posts(request).await?;
```

**File**: `thunder/thunder_service.rs:279-311`

Thunder is an in-memory store with Kafka ingestion:
- Sub-millisecond lookups
- Per-user post deques (original posts, replies, videos)
- Automatic retention-based trimming

**Output**: ~500 posts from followed accounts (marked `in_network = true`)

#### Source B: Phoenix Retrieval (Out-of-Network)
**File**: `home-mixer/sources/phoenix_source.rs:21-50`

```rust
let response = self.phoenix_retrieval_client
    .retrieve(user_id, sequence, PHOENIX_MAX_RESULTS)  // ~1000
    .await?;
```

**File**: `phoenix/recsys_retrieval_model.py:146-344`

Two-Tower architecture:
1. **User Tower**: Transformer encodes user + history → normalized embedding
2. **Candidate Tower**: MLP projects post + author → normalized embedding
3. **Similarity Search**: `top_k_indices = jax.lax.top_k(dot_product(user, corpus), k)`

```python
def _retrieve_top_k(self, user_representation, corpus_embeddings, top_k):
    scores = jnp.matmul(user_representation, corpus_embeddings.T)
    top_k_scores, top_k_indices = jax.lax.top_k(scores, top_k)
    return top_k_indices, top_k_scores
```

**Output**: ~1000 posts from global corpus (marked `in_network = false`)

**Combined**: ~1,500 candidate posts

---

### STAGE 3: Candidate Hydration

**File**: `home-mixer/candidate_pipeline/phoenix_candidate_pipeline.rs:100-106`

5 hydrators run in parallel:
1. `InNetworkCandidateHydrator` - Mark if author is followed
2. `CoreDataCandidateHydrator` - Tweet text, timestamps, relationships
3. `VideoDurationCandidateHydrator` - Video length
4. `SubscriptionHydrator` - Paywall status
5. `GizmoduckCandidateHydrator` - Author metadata (username, followers)

---

### STAGE 4: Pre-Scoring Filtering

**File**: `home-mixer/candidate_pipeline/phoenix_candidate_pipeline.rs:109-120`

10 filters run sequentially:

| Filter | Purpose | Example |
|--------|---------|---------|
| `DropDuplicatesFilter` | Remove duplicate tweet IDs | |
| `CoreDataHydrationFilter` | Remove failed metadata loads | |
| `AgeFilter` | Remove old posts | > 7 days old |
| `SelfTweetFilter` | Remove user's own posts | |
| `RetweetDeduplicationFilter` | One retweet per original | @bob and @carol RT same post → keep 1 |
| `IneligibleSubscriptionFilter` | Remove inaccessible paywalled content | |
| `PreviouslySeenPostsFilter` | Remove already-seen posts | Bloom filter check |
| `PreviouslyServedPostsFilter` | Remove recently-served posts | |
| `MutedKeywordFilter` | Remove posts with muted words | "giveaway" in text |
| `AuthorSocialgraphFilter` | Remove blocked/muted authors | |

**Example filtering**:
```
1,500 candidates
  → 1,485 after duplicates
  → 1,350 after age filter
  → 950 after seen posts
  → 915 after all filters
```

---

### STAGE 5: ML Scoring (The Core Algorithm)

#### 5.1 Phoenix Scorer
**File**: `home-mixer/scorers/phoenix_scorer.rs:19-76`

Calls the Grok transformer to predict engagement probabilities:

```rust
let result = self.phoenix_client
    .predict(user_id, sequence, tweet_infos)
    .await;
```

**File**: `phoenix/recsys_model.py:439-474`

The transformer processes:
- Input: `[USER_EMB] + [128 HISTORY ITEMS] + [32 CANDIDATES]`
- Special attention mask ensures candidates can't see each other

**File**: `phoenix/grok.py:39-71`

```python
def make_recsys_attn_mask(seq_len, candidate_start_offset):
    """Candidates attend to user+history and themselves, NOT other candidates"""
    causal_mask = jnp.tril(jnp.ones((1, 1, seq_len, seq_len)))
    attn_mask = causal_mask.at[:, :, candidate_start_offset:, candidate_start_offset:].set(0)
    # Add back self-attention diagonal
    candidate_indices = jnp.arange(candidate_start_offset, seq_len)
    attn_mask = attn_mask.at[:, :, candidate_indices, candidate_indices].set(1)
    return attn_mask
```

**Output per candidate** (19 predictions):
```
PhoenixScores {
    favorite_score: 0.42,      // P(like)
    reply_score: 0.08,         // P(reply)
    retweet_score: 0.15,       // P(retweet)
    quote_score: 0.05,         // P(quote)
    click_score: 0.55,         // P(click)
    profile_click_score: 0.12, // P(click author profile)
    vqv_score: 0.00,           // P(video quality view)
    share_score: 0.10,         // P(share)
    dwell_score: 0.70,         // P(dwell/read)
    follow_author_score: 0.03, // P(follow author)
    not_interested_score: 0.02,  // NEGATIVE
    block_author_score: 0.001,   // NEGATIVE
    mute_author_score: 0.002,    // NEGATIVE
    report_score: 0.001,         // NEGATIVE
    dwell_time: 12.5,            // Expected seconds
}
```

#### 5.2 Weighted Scorer
**File**: `home-mixer/scorers/weighted_scorer.rs:44-70`

Combines predictions into single score:

```rust
fn compute_weighted_score(candidate: &PostCandidate) -> f64 {
    let s = &candidate.phoenix_scores;

    Self::apply(s.favorite_score, FAVORITE_WEIGHT)          // +
        + Self::apply(s.reply_score, REPLY_WEIGHT)          // +
        + Self::apply(s.retweet_score, RETWEET_WEIGHT)      // +
        + Self::apply(s.share_score, SHARE_WEIGHT)          // +
        + Self::apply(s.dwell_time, DWELL_TIME_WEIGHT)      // +
        + Self::apply(s.follow_author_score, FOLLOW_WEIGHT) // +
        + Self::apply(s.not_interested_score, NOT_INTERESTED_WEIGHT)  // - (negative weight)
        + Self::apply(s.block_author_score, BLOCK_WEIGHT)             // - (negative weight)
        + Self::apply(s.mute_author_score, MUTE_WEIGHT)               // - (negative weight)
        + Self::apply(s.report_score, REPORT_WEIGHT)                  // - (negative weight)
}
```

**Formula**: `Final Score = Σ(weight_i × P(action_i))`

- Positive actions (like, retweet, share) → positive weights
- Negative actions (block, mute, report) → negative weights (push down content)

#### 5.3 Author Diversity Scorer
**File**: `home-mixer/scorers/author_diversity_scorer.rs:29-67`

Prevents feed domination by prolific authors:

```rust
fn multiplier(&self, position: usize) -> f64 {
    (1.0 - self.floor) * self.decay_factor.powf(position as f64) + self.floor
}
```

| Author's Post # | Multiplier (decay=0.8, floor=0.2) |
|-----------------|-----------------------------------|
| 1st | 1.00 (100%) |
| 2nd | 0.84 (84%) |
| 3rd | 0.71 (71%) |
| 5th | 0.53 (53%) |
| 10th | 0.31 (31%) |

#### 5.4 Out-of-Network Scorer
**File**: `home-mixer/scorers/oon_scorer.rs:12-38`

```rust
let updated_score = match c.in_network {
    Some(false) => base_score * OON_WEIGHT_FACTOR,  // e.g., 0.95
    _ => base_score,
};
```

Slight preference for followed accounts while allowing viral content.

---

### STAGE 6: Selection

**File**: `candidate-pipeline/candidate_pipeline.rs:310-316`

Sort by final score, select top K (e.g., 50):

```rust
fn select(&self, query: &Q, candidates: Vec<C>) -> Vec<C> {
    self.selector().select(query, candidates)  // TopKScoreSelector
}
```

---

### STAGE 7: Post-Selection Filtering

**File**: `home-mixer/filters/vf_filter.rs:11-33`

Final safety checks:
1. `VFFilter` - Remove deleted/spam/violence/gore posts
2. `DedupConversationFilter` - Dedupe conversation threads

---

## Key Design Decisions

### 1. No Hand-Engineered Features
The transformer learns relevance from engagement sequences. No manual feature engineering.

### 2. Candidate Isolation
Candidates can't attend to each other during scoring → consistent, cacheable scores.

### 3. Multi-Action Prediction
19 different actions predicted, not just "relevance". Negative actions (block, mute) push down content.

### 4. Hash-Based Embeddings
Multiple hash functions for robust embedding lookups (user: 2 hashes, item: 2, author: 2).

### 5. Two-Stage Retrieval + Ranking
- **Retrieval**: Fast two-tower model reduces millions → thousands
- **Ranking**: Expensive transformer only on manageable set

---

## File Reference

### Core Pipeline
- `home-mixer/server.rs` - gRPC endpoint
- `home-mixer/candidate_pipeline/phoenix_candidate_pipeline.rs` - Full pipeline config

### Sources
- `home-mixer/sources/thunder_source.rs` - In-network posts
- `home-mixer/sources/phoenix_source.rs` - ML retrieval
- `thunder/thunder_service.rs` - In-memory post store

### ML Models
- `phoenix/grok.py` - Grok transformer (attention, layers)
- `phoenix/recsys_model.py` - Ranking model
- `phoenix/recsys_retrieval_model.py` - Two-tower retrieval

### Scorers
- `home-mixer/scorers/phoenix_scorer.rs` - ML predictions
- `home-mixer/scorers/weighted_scorer.rs` - Combine to single score
- `home-mixer/scorers/author_diversity_scorer.rs` - Diversity
- `home-mixer/scorers/oon_scorer.rs` - Out-of-network adjustment

### Filters
- `home-mixer/filters/muted_keyword_filter.rs` - Muted words
- `home-mixer/filters/author_socialgraph_filter.rs` - Blocked/muted authors
- `home-mixer/filters/retweet_deduplication_filter.rs` - Dedupe retweets
- `home-mixer/filters/vf_filter.rs` - Visibility/safety

---

## Summary Statistics

| Metric | Value |
|--------|-------|
| Total Lines of Code | ~4,300 |
| Source Files | 72 |
| Languages | Rust (85%), Python (15%) |
| Components | 4 main |
| Filters | 12 pre-scoring + 2 post-scoring |
| Scorers | 4 sequential |
| Predicted Actions | 19 engagement types |
| Typical Latency | ~200ms end-to-end |
