/**
 * Binned-SAH bounding volume hierarchy over triangles, built on the CPU and
 * flattened into a GPU-friendly array.
 *
 * Node layout (32 bytes, matches `BVHNode` in WGSL):
 *   f32 min.x, min.y, min.z, u32 leftFirst,
 *   f32 max.x, max.y, max.z, u32 count
 * `count > 0` => leaf holding primitives [leftFirst, leftFirst + count)
 * `count == 0` => interior node whose children are leftFirst and leftFirst + 1
 *
 * Planned: two-level (TLAS/BLAS) so that moving objects don't rebuild everything,
 * and GPU refitting for skinned meshes.
 */

export const BVH_NODE_FLOATS = 8;
const BINS = 16;
const MAX_DEPTH = 40;
const MAX_LEAF_SIZE = 4;
const TRAVERSAL_COST = 1.0;

export interface BVH {
  /** Packed node data; use a Uint32Array view on `.buffer` for the u32 slots. */
  nodes: Float32Array<ArrayBuffer>;
  nodeCount: number;
  /** `order[i]` = original primitive index stored at leaf slot i. */
  order: Uint32Array;
  depth: number;
}

/**
 * @param bounds  6 floats per primitive: min xyz, max xyz
 * @param centroids 3 floats per primitive
 */
export function buildBVH(bounds: Float32Array, centroids: Float32Array, count: number): BVH {
  const nodes = new Float32Array(Math.max(1, 2 * count) * BVH_NODE_FLOATS);
  const nodesU = new Uint32Array(nodes.buffer);
  const order = new Uint32Array(count);
  for (let i = 0; i < count; i++) order[i] = i;

  let nodeCount = 1;
  let maxDepth = 0;

  const updateBounds = (node: number) => {
    const o = node * BVH_NODE_FLOATS;
    const first = nodesU[o + 3], n = nodesU[o + 7];
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = first; i < first + n; i++) {
      const b = order[i] * 6;
      x0 = Math.min(x0, bounds[b]); y0 = Math.min(y0, bounds[b + 1]); z0 = Math.min(z0, bounds[b + 2]);
      x1 = Math.max(x1, bounds[b + 3]); y1 = Math.max(y1, bounds[b + 4]); z1 = Math.max(z1, bounds[b + 5]);
    }
    if (n === 0) x0 = y0 = z0 = x1 = y1 = z1 = 0;
    nodes[o] = x0; nodes[o + 1] = y0; nodes[o + 2] = z0;
    nodes[o + 4] = x1; nodes[o + 5] = y1; nodes[o + 6] = z1;
  };

  const area = (x0: number, y0: number, z0: number, x1: number, y1: number, z1: number) => {
    const dx = x1 - x0, dy = y1 - y0, dz = z1 - z0;
    return dx < 0 ? 0 : dx * dy + dy * dz + dz * dx;
  };

  nodesU[3] = 0;
  nodesU[7] = count;
  updateBounds(0);

  const binCount = new Uint32Array(BINS);
  const binBounds = new Float32Array(BINS * 6);
  const rightArea = new Float32Array(BINS);
  const rightCount = new Uint32Array(BINS);

  const stack: [number, number][] = [[0, 0]];
  while (stack.length) {
    const [node, depth] = stack.pop()!;
    maxDepth = Math.max(maxDepth, depth);
    const o = node * BVH_NODE_FLOATS;
    const first = nodesU[o + 3], n = nodesU[o + 7];
    if (n <= MAX_LEAF_SIZE || depth >= MAX_DEPTH) continue;

    let bestAxis = -1, bestSplit = 0, bestCost = Infinity;
    let bestMin = 0, bestScale = 0;

    for (let axis = 0; axis < 3; axis++) {
      let cmin = Infinity, cmax = -Infinity;
      for (let i = first; i < first + n; i++) {
        const c = centroids[order[i] * 3 + axis];
        if (c < cmin) cmin = c;
        if (c > cmax) cmax = c;
      }
      if (cmax - cmin < 1e-12) continue;
      const scale = BINS / (cmax - cmin);

      binCount.fill(0);
      for (let b = 0; b < BINS; b++) {
        binBounds.set([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity], b * 6);
      }
      for (let i = first; i < first + n; i++) {
        const p = order[i];
        const b = Math.min(BINS - 1, Math.floor((centroids[p * 3 + axis] - cmin) * scale));
        binCount[b]++;
        const bb = b * 6, pb = p * 6;
        for (let k = 0; k < 3; k++) {
          binBounds[bb + k] = Math.min(binBounds[bb + k], bounds[pb + k]);
          binBounds[bb + 3 + k] = Math.max(binBounds[bb + 3 + k], bounds[pb + 3 + k]);
        }
      }

      // Sweep from the right to get areas/counts of the right partitions.
      let rx0 = Infinity, ry0 = Infinity, rz0 = Infinity, rx1 = -Infinity, ry1 = -Infinity, rz1 = -Infinity, rc = 0;
      for (let b = BINS - 1; b > 0; b--) {
        const bb = b * 6;
        rc += binCount[b];
        rx0 = Math.min(rx0, binBounds[bb]); ry0 = Math.min(ry0, binBounds[bb + 1]); rz0 = Math.min(rz0, binBounds[bb + 2]);
        rx1 = Math.max(rx1, binBounds[bb + 3]); ry1 = Math.max(ry1, binBounds[bb + 4]); rz1 = Math.max(rz1, binBounds[bb + 5]);
        rightCount[b] = rc;
        rightArea[b] = area(rx0, ry0, rz0, rx1, ry1, rz1);
      }
      // Sweep from the left and evaluate each split plane.
      let lx0 = Infinity, ly0 = Infinity, lz0 = Infinity, lx1 = -Infinity, ly1 = -Infinity, lz1 = -Infinity, lc = 0;
      for (let b = 0; b < BINS - 1; b++) {
        const bb = b * 6;
        lc += binCount[b];
        lx0 = Math.min(lx0, binBounds[bb]); ly0 = Math.min(ly0, binBounds[bb + 1]); lz0 = Math.min(lz0, binBounds[bb + 2]);
        lx1 = Math.max(lx1, binBounds[bb + 3]); ly1 = Math.max(ly1, binBounds[bb + 4]); lz1 = Math.max(lz1, binBounds[bb + 5]);
        const rcount = rightCount[b + 1];
        if (lc === 0 || rcount === 0) continue;
        const cost = lc * area(lx0, ly0, lz0, lx1, ly1, lz1) + rcount * rightArea[b + 1];
        if (cost < bestCost) {
          bestCost = cost;
          bestAxis = axis;
          bestSplit = b;
          bestMin = cmin;
          bestScale = scale;
        }
      }
    }

    if (bestAxis < 0) continue;
    const parentArea = area(nodes[o], nodes[o + 1], nodes[o + 2], nodes[o + 4], nodes[o + 5], nodes[o + 6]);
    const splitCost = TRAVERSAL_COST + bestCost / Math.max(parentArea, 1e-20);
    if (splitCost >= n) continue;

    // Partition primitives in place.
    let i = first, j = first + n - 1;
    while (i <= j) {
      const b = Math.min(BINS - 1, Math.floor((centroids[order[i] * 3 + bestAxis] - bestMin) * bestScale));
      if (b <= bestSplit) i++;
      else {
        const t = order[i];
        order[i] = order[j];
        order[j--] = t;
      }
    }
    const leftCount = i - first;
    if (leftCount === 0 || leftCount === n) continue;

    const left = nodeCount, right = nodeCount + 1;
    nodeCount += 2;
    const lo = left * BVH_NODE_FLOATS, ro = right * BVH_NODE_FLOATS;
    nodesU[lo + 3] = first;
    nodesU[lo + 7] = leftCount;
    nodesU[ro + 3] = i;
    nodesU[ro + 7] = n - leftCount;
    nodesU[o + 3] = left;
    nodesU[o + 7] = 0;
    updateBounds(left);
    updateBounds(right);
    stack.push([right, depth + 1], [left, depth + 1]);
  }

  return { nodes: nodes.slice(0, nodeCount * BVH_NODE_FLOATS), nodeCount, order, depth: maxDepth };
}
