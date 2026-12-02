"""Causal anonymous walk sampling.

Walks start from the target node and go backward in time. At every step one interaction of the
current node that happened strictly before the current time is drawn with probability
proportional to exp(alpha * (t_e - t_prev)) (Eq. 3). Interactions are traversed as undirected
edges; the original direction is kept as a feature (1 = incoming, 2 = outgoing, 0 = padding).
"""
import numpy as np
from numba import njit, prange


# ==========================================
# 1. Temporal CSR
# ==========================================
@njit(cache=True)
def build_temporal_csr(events, num_nodes):
    """events: [E, 4] (t, u, v, edge_idx) sorted by time."""
    num_events = len(events)
    degrees = np.zeros(num_nodes, dtype=np.int64)
    for i in range(num_events):
        u = np.int64(events[i, 1])
        v = np.int64(events[i, 2])
        degrees[u] += 1
        degrees[v] += 1

    offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    for i in range(num_nodes):
        offsets[i + 1] = offsets[i] + degrees[i]

    # events are sorted by time, so each node's list is sorted by time as well
    max_edges = 2 * num_events
    edge_to = np.zeros(max_edges, dtype=np.int64)
    edge_time = np.zeros(max_edges, dtype=np.float64)
    edge_dir = np.zeros(max_edges, dtype=np.int64)
    edge_idx_arr = np.zeros(max_edges, dtype=np.int64)

    pos = offsets.copy()
    for i in range(num_events):
        t = events[i, 0]
        u = np.int64(events[i, 1])
        v = np.int64(events[i, 2])
        e_idx = np.int64(events[i, 3])

        # u -> v (outgoing for u)
        p_u = pos[u]
        edge_to[p_u] = v
        edge_time[p_u] = t
        edge_dir[p_u] = 2
        edge_idx_arr[p_u] = e_idx
        pos[u] += 1

        # v -> u (incoming for v)
        p_v = pos[v]
        edge_to[p_v] = u
        edge_time[p_v] = t
        edge_dir[p_v] = 1
        edge_idx_arr[p_v] = e_idx
        pos[v] += 1

    return offsets, edge_to, edge_time, edge_dir, edge_idx_arr


@njit(cache=True)
def build_cum_weights(offsets, edge_time, alpha):
    """Per-node prefix sums of exp(alpha * (t_e - t_first)).

    The factor exp(-alpha * t_prev) of Eq. 3 cancels after normalisation, so a draw only needs
    the prefix sums of the eligible part of the list.
    """
    cum_weights = np.zeros(len(edge_time), dtype=np.float64)
    for n in range(len(offsets) - 1):
        acc = 0.0
        for p in range(offsets[n], offsets[n + 1]):
            acc += np.exp(alpha * (edge_time[p] - edge_time[offsets[n]]))
            cum_weights[p] = acc
    return cum_weights


# ==========================================
# 2. Hitting counts + walks
# ==========================================
@njit(cache=True)
def compute_cawn_count_vectors(walk_nodes_batch, num_walks, walk_length):
    """Position-wise hitting counts (Eq. 1) within one view.

    walk_nodes_batch: [num_walks, walk_length], -1 = padding
    returns count_vectors: [num_walks, walk_length, walk_length], where
            count_vectors[w, p] = g(n_{w,p}; W) and padded positions stay zero
    """
    max_unique = num_walks * walk_length
    unique_nodes = np.zeros(max_unique, dtype=np.int64)
    n_unique = 0

    for w in range(num_walks):
        for p in range(walk_length):
            nid = walk_nodes_batch[w, p]
            if nid == -1:
                continue
            found = False
            for k in range(n_unique):
                if unique_nodes[k] == nid:
                    found = True
                    break
            if not found:
                unique_nodes[n_unique] = nid
                n_unique += 1

    counts = np.zeros((n_unique, walk_length), dtype=np.float32)
    for w in range(num_walks):
        for p in range(walk_length):
            nid = walk_nodes_batch[w, p]
            if nid == -1:
                continue
            for k in range(n_unique):
                if unique_nodes[k] == nid:
                    counts[k, p] += 1.0
                    break

    count_vectors = np.zeros((num_walks, walk_length, walk_length), dtype=np.float32)
    for w in range(num_walks):
        for p in range(walk_length):
            nid = walk_nodes_batch[w, p]
            if nid == -1:
                continue
            for k in range(n_unique):
                if unique_nodes[k] == nid:
                    for d in range(walk_length):
                        count_vectors[w, p, d] = counts[k, d]
                    break

    return count_vectors


@njit(cache=True)
def csr_temporal_random_walk(start_node, start_time, offsets, edge_to, edge_time, edge_dir, edge_idx_arr,
                             cum_weights, walk_length, num_walks, num_neighbors):
    """One view: num_walks causal walks from (start_node, start_time) and num_neighbors first hops."""
    walk_nodes_batch = np.full((num_walks, walk_length), -1, dtype=np.int64)
    walk_edges_batch = np.zeros((num_walks, walk_length - 1), dtype=np.int64)
    walk_dirs_batch = np.zeros((num_walks, walk_length - 1), dtype=np.int64)
    walk_delta_ts_batch = np.zeros((num_walks, walk_length - 1), dtype=np.float64)
    walk_mask_batch = np.ones((num_walks, walk_length - 1), dtype=np.bool_)

    first_hop_neighbors_id = np.zeros(num_walks, dtype=np.int64)
    first_hop_neighbors_edge = np.zeros(num_walks, dtype=np.int64)
    first_hop_neighbors_delta = np.zeros(num_walks, dtype=np.float64)
    first_hop_neighbors_dir = np.zeros(num_walks, dtype=np.int64)
    first_hop_count = 0

    for w in range(num_walks):
        curr_node = start_node
        curr_time = start_time
        walk_nodes_batch[w, 0] = curr_node

        for step in range(walk_length - 1):
            start_p = offsets[curr_node]
            end_p = offsets[curr_node + 1]

            # interactions strictly earlier than curr_time
            valid_count = np.searchsorted(edge_time[start_p:end_p], curr_time, side='left')
            if valid_count == 0:
                break
            recent_end = start_p + valid_count

            # P(e) ~ exp(alpha * (t_e - curr_time)) over all eligible interactions
            cw = cum_weights[start_p:recent_end]
            chosen_p = start_p + np.searchsorted(cw, np.random.rand() * cw[-1], side='right')
            if chosen_p >= recent_end:
                chosen_p = recent_end - 1

            walk_nodes_batch[w, step + 1] = edge_to[chosen_p]
            walk_edges_batch[w, step] = edge_idx_arr[chosen_p]
            walk_dirs_batch[w, step] = edge_dir[chosen_p]
            walk_delta_ts_batch[w, step] = start_time - edge_time[chosen_p]
            walk_mask_batch[w, step] = False

            if step == 0:
                first_hop_neighbors_id[first_hop_count] = edge_to[chosen_p]
                first_hop_neighbors_edge[first_hop_count] = edge_idx_arr[chosen_p]
                first_hop_neighbors_delta[first_hop_count] = start_time - edge_time[chosen_p]
                first_hop_neighbors_dir[first_hop_count] = edge_dir[chosen_p]
                first_hop_count += 1

            curr_node = edge_to[chosen_p]
            curr_time = edge_time[chosen_p]

    # src of step s = position s, dst of step s = position s + 1
    count_vectors = compute_cawn_count_vectors(walk_nodes_batch, num_walks, walk_length)
    src_cv = np.zeros((num_walks, walk_length - 1, walk_length), dtype=np.float32)
    dst_cv = np.zeros((num_walks, walk_length - 1, walk_length), dtype=np.float32)
    for w in range(num_walks):
        for s in range(walk_length - 1):
            for d in range(walk_length):
                src_cv[w, s, d] = count_vectors[w, s, d]
                dst_cv[w, s, d] = count_vectors[w, s + 1, d]

    # node without history: keep the first (empty) token so attention is defined
    if first_hop_count == 0:
        for w in range(num_walks):
            walk_mask_batch[w, 0] = False

    # first-order neighbours: first hops of num_neighbors distinct walks;
    # left as padding (id 0, edge 0, dir 0) when the node has no history
    n_ids = np.zeros(num_neighbors, dtype=np.int64)
    n_edges = np.zeros(num_neighbors, dtype=np.int64)
    n_deltas = np.zeros(num_neighbors, dtype=np.float64)
    n_dirs = np.zeros(num_neighbors, dtype=np.int64)

    vis = np.zeros(first_hop_count, dtype=np.int32)
    if first_hop_count > 0:
        for i in range(num_neighbors):
            idx = np.random.randint(0, first_hop_count)
            while vis[idx] == 1:
                idx = np.random.randint(0, first_hop_count)
            vis[idx] = 1
            n_ids[i] = first_hop_neighbors_id[idx]
            n_edges[i] = first_hop_neighbors_edge[idx]
            n_deltas[i] = first_hop_neighbors_delta[idx]
            n_dirs[i] = first_hop_neighbors_dir[idx]

    return (src_cv, dst_cv, walk_edges_batch, walk_delta_ts_batch, walk_dirs_batch, walk_mask_batch,
            n_ids, n_edges, n_deltas, n_dirs)


@njit(parallel=True, cache=True)
def parallel_sample_walks(nodes, t_refs, qids, seed, offsets, edge_to, edge_time, edge_dir, edge_idx_arr,
                          cum_weights, walk_length, num_walks, num_neighbors):
    B = len(nodes)
    S = walk_length - 1
    out_src_cv = np.zeros((B, num_walks, S, walk_length), dtype=np.float32)
    out_dst_cv = np.zeros((B, num_walks, S, walk_length), dtype=np.float32)
    out_edges = np.zeros((B, num_walks, S), dtype=np.int64)
    out_deltas = np.zeros((B, num_walks, S), dtype=np.float64)
    out_dirs = np.zeros((B, num_walks, S), dtype=np.int64)
    out_mask = np.ones((B, num_walks, S), dtype=np.bool_)
    out_n_ids = np.zeros((B, num_neighbors), dtype=np.int64)
    out_n_edges = np.zeros((B, num_neighbors), dtype=np.int64)
    out_n_deltas = np.zeros((B, num_neighbors), dtype=np.float64)
    out_n_dirs = np.zeros((B, num_neighbors), dtype=np.int64)

    for i in prange(B):
        # one random stream per query: samples do not depend on batching or threads
        np.random.seed((seed * 1000003 + qids[i]) & 0xFFFFFFFF)
        res = csr_temporal_random_walk(nodes[i], t_refs[i], offsets, edge_to, edge_time, edge_dir,
                                       edge_idx_arr, cum_weights, walk_length, num_walks, num_neighbors)
        out_src_cv[i] = res[0]
        out_dst_cv[i] = res[1]
        out_edges[i] = res[2]
        out_deltas[i] = res[3]
        out_dirs[i] = res[4]
        out_mask[i] = res[5]
        out_n_ids[i] = res[6]
        out_n_edges[i] = res[7]
        out_n_deltas[i] = res[8]
        out_n_dirs[i] = res[9]

    return (out_src_cv, out_dst_cv, out_edges, out_deltas, out_dirs, out_mask,
            out_n_ids, out_n_edges, out_n_deltas, out_n_dirs)


# ==========================================
# 3. Python entry
# ==========================================
class TemporalWalkSampler:
    def __init__(self, events, num_nodes, alpha, num_walks=32, walk_len=4, num_neighbors=16):
        if num_neighbors > num_walks:
            raise ValueError("num_neighbors must not exceed num_walks")
        self.alpha = float(alpha)
        self.num_walks = num_walks
        self.walk_len = walk_len
        self.num_neighbors = num_neighbors

        events_np = np.stack([events.ts, events.src, events.dst, events.eid], axis=1).astype(np.float64)
        self.offsets, self.edge_to, self.edge_time, self.edge_dir, self.edge_idx_arr = \
            build_temporal_csr(events_np, num_nodes)

        starts, ends = self.offsets[:-1], self.offsets[1:]
        nonempty = ends > starts
        span = float(np.max(self.edge_time[ends[nonempty] - 1] - self.edge_time[starts[nonempty]])) \
            if nonempty.any() else 0.0
        if self.alpha * span > 700:
            raise ValueError(f"alpha * time span = {self.alpha * span:.0f} overflows exp()")
        self.cum_weights = build_cum_weights(self.offsets, self.edge_time, self.alpha)

    def sample(self, nodes, t_refs, seed, qids=None):
        """One view per query, using interactions strictly before t_refs.

        Returns numpy arrays (S = walk_len - 1 interaction steps, ordered from most recent):
          walk_src_counts, walk_dst_counts  [B, K, S, L]
          walk_edge_idxs, walk_delta_ts, walk_dirs, walk_padding_mask  [B, K, S]
          neighbor_ids, neighbor_edge_idxs, neighbor_delta_ts, neighbor_dirs  [B, N]
        Elapsed times are log(1 + t_ref - t_e).
        """
        nodes = np.ascontiguousarray(nodes, dtype=np.int64)
        t_refs = np.ascontiguousarray(t_refs, dtype=np.float64)
        qids = np.arange(len(nodes), dtype=np.int64) if qids is None else np.ascontiguousarray(qids, np.int64)
        res = parallel_sample_walks(
            nodes, t_refs, qids, int(seed) & 0x7FFFFFFF,
            self.offsets, self.edge_to, self.edge_time, self.edge_dir, self.edge_idx_arr, self.cum_weights,
            self.walk_len, self.num_walks, self.num_neighbors,
        )
        return {
            "walk_src_counts": res[0],
            "walk_dst_counts": res[1],
            "walk_edge_idxs": res[2],
            "walk_delta_ts": np.log1p(res[3]).astype(np.float32),
            "walk_dirs": res[4],
            "walk_padding_mask": res[5],
            "neighbor_ids": res[6],
            "neighbor_edge_idxs": res[7],
            "neighbor_delta_ts": np.log1p(res[8]).astype(np.float32),
            "neighbor_dirs": res[9],
        }
