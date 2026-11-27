// Fast drop-in for makefun-diff 1.0.0: run(input) returns exactly the patch
// makefun-diff 1.0.0 returns for { old, new }, as one string.
//
// Strategy (my own implementation, written from the rule in the competition
// kit, not from the baseline's code): split each text into lines once, hash
// every distinct line to a small integer, trim the common prefix and suffix
// on integers, then run Myers's greedy search on Int32Arrays with the same
// tie-break the rule states (deletion wins a tie, no move past either end,
// no edge-diagonal pruning, every run of equal lines followed), keeping the
// whole V history so the exact first path to both ends can be walked back,
// and finally render the patch with the same hunk rules (3 kept lines of
// context, runs at most 6 kept lines apart sharing a hunk, "%" after a
// line with no trailing newline, identical texts give the header alone).
//
// Speed comes from integers instead of string compares, one flat Int32Array
// for the V history (a row per edit count, stored as x + 1 so 0 means "no
// path" and a fresh array needs no filling), running pointers into the
// previous row, subarray views for the snakes, and a V buffer reused across
// run() calls (run is synchronous and the harness answers cases one at a
// time, so no two calls overlap).

const KEEP = 0;
const DEL = 1;
const INS = 2;

// The V history buffer, reused across run() calls: run() is synchronous and
// the harness answers cases one at a time, so no two calls overlap. Every
// slot a search reads is written by that search first (values, zeroes for
// dead diagonals, and the row sentinels), so stale rows never leak in.
let _V = null;
let _cap = 0;

/** Split a text into its lines' parts and intern each part to an integer. */
function tokenize(text, intern) {
  if (text === '') return { parts: [''], ids: new Int32Array(0), bare: false };
  const parts = text.split('\n');
  const endsNL = text.charCodeAt(text.length - 1) === 10;
  const n = endsNL ? parts.length - 1 : parts.length;
  const ids = new Int32Array(n);
  const bare = !endsNL;
  let nextId = intern.size;
  for (let i = 0; i < n; i++) {
    let id = intern.get(parts[i]);
    if (id === undefined) {
      id = nextId++;
      intern.set(parts[i], id);
    }
    // A line's identity is its part plus whether it ends with "\n"; only
    // the last line of a text can lack one, so one extra bit is enough.
    ids[i] = id + id + (bare && i === n - 1 ? 1 : 0);
  }
  return { parts, ids, bare };
}

/** The edit runs of the trimmed slices, as [kind, count] pairs. */
function editRuns(A, a0, n, B, b0, m) {
  if (n === 0) return m === 0 ? [] : [[INS, m]];
  if (m === 0) return [[DEL, n]];

  // V history in one flat Int32Array. Row d holds d + 3 slots: a 0 sentinel,
  // the d + 1 values for k = -d, -d + 2, ..., d, and a 0 sentinel. Row d
  // starts at off(d) = d * (d + 5) / 2; value (d, k) sits at
  // off(d) + 1 + (k + d) / 2. A value is the furthest old-lines-consumed
  // count x after d edits and the snake that follows them, plus one, or 0
  // when no path of d edits reaches that diagonal.
  const As = A.subarray(a0, a0 + n);
  const Bs = B.subarray(b0, b0 + m);
  let V = _V;
  let cap = _cap;
  if (V === null) {
    cap = 1 << 23;
    V = new Int32Array(cap);
    _V = V;
    _cap = cap;
  }
  const off = (d) => (d * (d + 5)) >> 1;
  const ensure = (d) => {
    const need = off(d) + d + 3;
    if (need <= cap) return;
    let next = cap;
    while (next < need) next *= 2;
    const grown = new Int32Array(next);
    grown.set(V);
    V = grown;
    cap = next;
    _V = V;
    _cap = cap;
  };

  // d = 0: the snake from (0, 0).
  let x = 0;
  let y = 0;
  while (x < n && y < m && As[x] === Bs[y]) {
    x++;
    y++;
  }
  V[1] = x + 1;
  let D = 0;
  let kFinal = 0;
  if (x !== n || y !== m) {
    outer: for (let d = 1; ; d++) {
      ensure(d);
      const basePrev = off(d - 1);
      const baseCur = off(d);
      // Running reads into the previous row: for k, the deletion candidate
      // is the value at diagonal k - 1 and the insertion candidate the one
      // at k + 1; both step by one slot as k steps by two, and the row's
      // sentinels stand in for the missing candidate past either edge.
      V[basePrev] = 0;
      V[basePrev + d + 1] = 0;
      let pD = basePrev;
      let pI = basePrev + 1;
      for (let k = -d; k <= d; k += 2) {
        const sDelPrev = V[pD++];
        const sInsPrev = V[pI++];
        const xd = sDelPrev !== 0 && sDelPrev <= n ? sDelPrev : -1;
        const xi = sInsPrev !== 0 && sInsPrev - (k + 2) < m ? sInsPrev - 1 : -1;
        if (xd < 0 && xi < 0) {
          V[baseCur + 1 + ((k + d) >> 1)] = 0;
          continue;
        }
        // Deletion wins a tie, exactly as the rule states.
        let xx = xd >= xi ? xd : xi;
        let yy = xx - k;
        while (xx < n && yy < m && As[xx] === Bs[yy]) {
          xx++;
          yy++;
        }
        V[baseCur + 1 + ((k + d) >> 1)] = xx + 1;
        if (xx === n && yy === m) {
          D = d;
          kFinal = k;
          break outer;
        }
      }
    }
  }

  // Walk the first path back from (n, m), redoing each step's choice from
  // the stored V rows so the tie-break is the forward search's own.
  const segs = [];
  x = n;
  y = m;
  let k = kFinal;
  for (let d = D; d >= 1; d--) {
    const basePrev = off(d - 1);
    const xDelPrev = V[basePrev + 1 + ((k - 1 + d - 1) >> 1)] - 1;
    const xInsPrev = V[basePrev + 1 + ((k + 1 + d - 1) >> 1)] - 1;
    const xd = xDelPrev >= 0 && xDelPrev < n ? xDelPrev + 1 : -1;
    const xi = xInsPrev >= 0 && xInsPrev - (k + 1) < m ? xInsPrev : -1;
    let isDel;
    let xEdit;
    if (xd >= xi) {
      isDel = true;
      xEdit = xd;
    } else {
      isDel = false;
      xEdit = xi;
    }
    const keep = x - xEdit;
    if (keep > 0) segs.push([KEEP, keep]);
    segs.push([isDel ? DEL : INS, 1]);
    if (isDel) {
      x = xDelPrev;
      y = xDelPrev - (k - 1);
      k = k - 1;
    } else {
      x = xInsPrev;
      y = xInsPrev - (k + 1);
      k = k + 1;
    }
  }
  if (x > 0) segs.push([KEEP, x]);
  segs.reverse();
  const runs = [];
  for (let i = 0; i < segs.length; i++) {
    const kind = segs[i][0];
    const count = segs[i][1];
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === kind) last[1] += count;
    else runs.push([kind, count]);
  }
  return runs;
}

/** make.fun's own patch of input.old into input.new, as one string. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const intern = new Map();
  const a = tokenize(input.old, intern);
  const b = tokenize(input.new, intern);
  const A = a.ids;
  const B = b.ids;
  const n = A.length;
  const m = B.length;

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  const lim = n < m ? n : m;
  while (prefix < lim && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  const remA = n - prefix;
  const remB = m - prefix;
  const slim = remA < remB ? remA : remB;
  while (suffix < slim && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  const mid = editRuns(A, prefix, remA - suffix, B, prefix, remB - suffix);
  const runs = [];
  const pushRun = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last[0] === kind) last[1] += count;
    else runs.push([kind, count]);
  };
  pushRun(KEEP, prefix);
  for (let i = 0; i < mid.length; i++) pushRun(mid[i][0], mid[i][1]);
  pushRun(KEEP, suffix);

  // The change runs: each a stretch of deletions and insertions between two
  // kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < runs.length; i++) {
    const kind = runs[i][0];
    const count = runs[i][1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DEL) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }

  // The hunks: change runs at most 6 kept lines apart share one.
  const hunks = [];
  for (let i = 0; i < changes.length; i++) {
    const c = changes[i];
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }

  // A line as the patch writes it: its op, the line, a newline, and "%" on
  // a line of its own when the line had no trailing newline.
  const chunks = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const emit = (op, parts, idx, nLines, bare) => {
    if (bare && idx === nLines - 1) chunks.push(op + parts[idx] + '\n%\n');
    else chunks.push(op + parts[idx] + '\n');
  };
  const aParts = a.parts;
  const bParts = b.parts;
  for (let hi = 0; hi < hunks.length; hi++) {
    const h = hunks[hi];
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = first.o - 3 < 0 ? 0 : first.o - 3;
    const newStart = first.p - (first.o - oldStart);
    const after = n - (last.o + last.dels) < 3 ? n - (last.o + last.dels) : 3;
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    chunks.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (let ci = 0; ci < h.length; ci++) {
      const c = h[ci];
      for (; at < c.o; at++) emit('=', aParts, at, n, a.bare);
      for (let i = 0; i < c.dels; i++) emit('-', aParts, c.o + i, n, a.bare);
      for (let i = 0; i < c.ins; i++) emit('+', bParts, c.p + i, m, b.bare);
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) emit('=', aParts, at, n, a.bare);
  }
  return chunks.join('');
}
