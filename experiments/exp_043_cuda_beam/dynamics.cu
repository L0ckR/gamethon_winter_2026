// Local observation model. One GPU thread advances a whole joint plan in one
// opponent scenario.
#include <algorithm>
#include <cstdint>
#include <cuda_runtime.h>
struct Unit {
  int p, hp, f, cd, imm, coins, cheese, armor, belt, boots;
};
struct Item {
  int p, coins, cheese, armor, belt, boots;
};
struct Action {
  int target, heal, face, boost, len, path[17];
};
struct Input {
  const unsigned char *grid;
  const Unit *unit;
  const Item *loot;
  const Action *act;
  const float *prior;
  int w, h, n, allies, items, roots, counterdash, base_dash, use_leaf;
  float leaf[8];
};
struct State {
  Unit u[32];
  Item loot[64];
  float utility;
  int root, nloot;
};
struct Value {
  float score;
  int root;
  uint64_t hash;
};
struct Work {
  Input in{};
  State *prev = nullptr, *next = nullptr;
  Value *values = nullptr;
  int *ids = nullptr;
  const float *weights = nullptr;
};
constexpr int scenarios = 3;
#define TRY(expr)                                                              \
  do {                                                                         \
    cudaError_t err = (expr);                                                  \
    if (err != cudaSuccess)                                                    \
      return int(err);                                                         \
  } while (0)
template <class T> int upload(const T *src, const T **dst, size_t n) {
  T *ptr = nullptr;
  TRY(cudaMalloc(&ptr, std::max(n, size_t(1)) * sizeof(T)));
  *dst = ptr;
  if (n)
    TRY(cudaMemcpy(ptr, src, n * sizeof(T), cudaMemcpyHostToDevice));
  return 0;
}
extern "C" int gpu_open(const Input *src, int cap, void **result) {
  auto *w = new Work;
  *result = w;
  auto &i = w->in;
  i = *src;
  i.grid = nullptr;
  i.unit = nullptr;
  i.loot = nullptr;
  i.act = nullptr;
  i.prior = nullptr;
  int e;
  if ((e = upload(src->grid, &i.grid, i.w * i.h)) ||
      (e = upload(src->unit, &i.unit, i.n)) ||
      (e = upload(src->loot, &i.loot, i.items)) ||
      (e = upload(src->act, &i.act, i.roots * i.allies)) ||
      (e = upload(src->prior, &i.prior, i.roots)))
    return e;
  TRY(cudaMalloc(&w->prev, cap * scenarios * sizeof(State)));
  TRY(cudaMalloc(&w->next, cap * scenarios * sizeof(State)));
  TRY(cudaMalloc(&w->ids, cap * sizeof(int)));
  TRY(cudaMalloc(&w->values, cap * sizeof(Value)));
  return 0;
}
extern "C" int gpu_set_weights(void *ctx, const float *weights) {
  auto *w = (Work *)ctx;
  return upload(weights, &w->weights, w->in.roots * scenarios);
}
extern "C" void gpu_close(void *ctx) {
  if (!ctx)
    return;
  auto *w = (Work *)ctx;
  cudaFree((void *)w->in.grid);
  cudaFree((void *)w->in.unit);
  cudaFree((void *)w->in.loot);
  cudaFree((void *)w->in.act);
  cudaFree((void *)w->in.prior);
  cudaFree((void*)w->weights);
  cudaFree(w->prev);
  cudaFree(w->next);
  cudaFree(w->values);
  cudaFree(w->ids);
  delete w;
}
__device__ int stepdir(int f, int w) {
  return f == 0 ? -w : f == 1 ? 1 : f == 2 ? w : -1;
}
__device__ int dist(int a, int b, int w) {
  return abs(a % w - b % w) + abs(a / w - b / w);
}
__device__ bool open_cell(Input i, int p, int origin) {
  return p >= 0 && p < i.w * i.h && dist(p, origin, i.w) == 1 &&
         i.grid[p] >= 2 && (i.grid[p] != 3 || i.grid[origin] == 3);
}
__device__ Action intent(Input i, State &s, int k, int mode, bool opponent) {
  Action a{};
  a.target = -1;
  a.face = -1;
  auto &m = s.u[k];
  int nearest = -1, range = 100000;
  for (int z = opponent ? 0 : i.allies; z < (opponent ? i.allies : i.n); z++) {
    int d = dist(m.p, s.u[z].p, i.w);
    if (s.u[z].hp > 0 && d < range) {
      range = d;
      nearest = z;
    }
  }
  if (mode == 0 || nearest < 0)
    return a;
  if (mode == 2 && m.hp <= 50 && m.cheese) {
    a.heal = 1;
    return a;
  }
  int goal = s.u[nearest].p;
  if (range == 1 && goal == m.p + stepdir(m.f, i.w) && m.cd == 0 && mode != 3) {
    a.target = nearest;
    a.path[0] = goal;
    a.len = 1;
    return a;
  }
  if (i.counterdash && opponent && mode == 1 && m.cd == 0 &&
      range <= i.base_dash + 2 * (m.boots > 0) + 1) {
    int p = m.p;
    for (int j = 0; j < range; j++) {
      int q = p + stepdir(m.f, i.w);
      if (!open_cell(i, q, p))
        break;
      a.path[j] = q;
      if (q == goal) {
        a.target = nearest;
        a.len = j + 1;
        return a;
      }
      p = q;
    }
  }
  if (mode == 4 || mode == 7) {
    int best = 100000;
    for (int z = 0; z < s.nloot; z++)
      if (s.loot[z].coins || s.loot[z].cheese) {
        int d = dist(m.p, s.loot[z].p, i.w);
        if (d < best) {
          best = d;
          goal = s.loot[z].p;
        }
      }
  }
  int best = mode == 3 ? -100000 : 100000;
  for (int j = 0; j < 4; j++) {
    int f = (j + k + mode) % 4, p = m.p + stepdir(f, i.w);
    if (!open_cell(i, p, m.p))
      continue;
    int d = dist(p, goal, i.w);
    if ((mode == 3 ? d > best : d < best)) {
      best = d;
      a.face = f;
      a.path[0] = p;
      a.len = (mode == 5 || p == s.u[nearest].p || goal == m.p) ? 0 : 1;
    }
  }
  return a;
}
// Resolve end-cell contention simultaneously, with the shortest unique path
// winning.
__device__ void movement(Input i, State &s, Action *a, bool dash,
                         bool allow_unknown) {
  int len[32] = {}, ends[32];
  bool shorten[32], blocked[32] = {};
  for (int k = 0; k < i.n; k++) {
    if (s.u[k].hp <= 0 || (a[k].target >= 0) != dash)
      continue;
    int p = s.u[k].p;
    for (int j = 0; j < a[k].len - int(dash); j++) {
      int q = a[k].path[j];
      bool unknown = allow_unknown && q >= 0 && q < i.w * i.h &&
                     i.grid[q] == 0 && dist(q, p, i.w) == 1;
      if (!unknown && !open_cell(i, q, p)) {
        blocked[k] = true;
        break;
      }
      len[k]++;
      p = q;
    }
  }
  for (int iter = 0; iter < 32; iter++) {
    for (int k = 0; k < i.n; k++)
      ends[k] = len[k] ? a[k].path[len[k] - 1] : s.u[k].p;
    bool any = false;
    for (int k = 0; k < i.n; k++) {
      shorten[k] = false;
      if (!len[k] || s.u[k].hp <= 0)
        continue;
      for (int j = 0; j < i.n; j++)
        if (k != j && s.u[j].hp > 0 && ends[k] == ends[j] && len[j] <= len[k]) {
          shorten[k] = true;
          any = true;
          break;
        }
    }
    if (!any)
      break;
    for (int k = 0; k < i.n; k++)
      if (shorten[k]) {
        len[k]--;
        blocked[k] = true;
      }
  }
  for (int k = 0; k < i.n; k++) {
    if (len[k]) {
      int old = s.u[k].p, last = a[k].path[len[k] - 1];
      int before = len[k] > 1 ? a[k].path[len[k] - 2] : old;
      for (int j = 0; j < len[k]; j++)
        if (i.grid[old] == 3 && i.grid[a[k].path[j]] != 3) {
          s.u[k].imm = 5;
          break;
        }
      if (!dash)
        for (int f = 0; f < 4; f++)
          if (last - before == stepdir(f, i.w))
            s.u[k].f = f;
      s.u[k].p = last;
    }
    if (dash && blocked[k])
      a[k].target =
          -2; // mark interrupted attacker; no subsequent ordinary movement
  }
}
__global__ void advance(Input i, const State *prev, State *next, const int *ids,
                        int ply, int count) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= count * scenarios)
    return;
  int branch = t / scenarios, scenario = t % scenarios;
  State &s = next[t];
  if (ply)
    s = prev[ids[branch / 8] * scenarios + scenario];
  else {
    s.root = branch;
    s.nloot = i.items;
    s.utility = i.prior[branch];
    for (int k = 0; k < i.n; k++)
      s.u[k] = i.unit[k];
    for (int k = 0; k < i.items; k++)
      s.loot[k] = i.loot[k];
  }
  Action actions[32];
  int damage[32] = {};
  for (int k = 0; k < i.n; k++) {
    actions[k] = (!ply && k < i.allies)
                     ? i.act[branch * i.allies + k]
                     : intent(i, s, k,
                              k < i.allies ? branch % 8
                                           : (scenario == 0   ? 0
                                              : scenario == 1 ? 1
                                                              : 3),
                              k >= i.allies);
  }
  for (int k = 0; k < i.n; k++) {
    auto &a = actions[k];
    auto &m = s.u[k];
    if (m.hp <= 0)
      continue;
    if (a.target >= 0) {
      m.cd = 4;
      m.cheese -= a.boost;
    } else if (a.heal && m.hp < 100) {
      int eat = min(a.heal, m.cheese);
      m.cheese -= eat;
      m.hp = min(100, m.hp + 50 * eat);
    } else if (!a.len && a.face >= 0)
      m.f = a.face;
  }
  bool allow_unknown = i.counterdash >= 2 && scenario != 2;
  movement(i, s, actions, true, allow_unknown);
  for (int k = 0; k < i.n; k++)
    if (actions[k].target >= 0 && s.u[k].hp > 0)
      s.u[k].imm = 0;
  for (int k = 0; k < i.n; k++) {
    int z = actions[k].target;
    if (z < 0 || s.u[k].hp <= 0 || s.u[z].imm)
      continue;
    auto &m = s.u[k];
    auto &victim = s.u[z];
    if (victim.armor) {
      victim.armor = 0;
      continue;
    }
    damage[z] += m.f == victim.f ? 50 : ((m.f + 2) % 4 == victim.f ? 20 : 30);
  }
  for (int k = 0; k < i.n; k++) {
    auto &m = s.u[k];
    if (m.hp <= 0)
      continue;
    float sign = k < i.allies ? -1.f : 1.f;
    s.utility += sign * .035f * min(m.hp, damage[k]);
    m.hp = max(0, m.hp - damage[k]);
    if (!m.hp) {
      s.utility += sign * (7.f + (k < i.allies ? m.coins : 0));
      int z = 0;
      while (z < s.nloot && s.loot[z].p != m.p)
        z++;
      if (z == s.nloot && s.nloot < 64)
        s.loot[s.nloot++] = {m.p, 0, 0};
      if (z < s.nloot) {
        s.loot[z].coins += m.coins;
        s.loot[z].cheese += m.cheese;
        s.loot[z].armor += m.armor;
        s.loot[z].belt += m.belt;
        s.loot[z].boots += m.boots;
      }
      m.coins = m.cheese = m.armor = m.belt = m.boots = 0;
    }
    if (actions[k].target == -2)
      actions[k].len = 0;
  }
  movement(i, s, actions, false, allow_unknown);
  for (int k = 0; k < i.n; k++) {
    auto &m = s.u[k];
    if (m.hp <= 0)
      continue;
    for (int z = 0; z < s.nloot; z++)
      if (s.loot[z].p == m.p) {
        int take = min(s.loot[z].coins, 5 + 2 * (m.belt > 0) - m.coins);
        m.coins += take;
        s.loot[z].coins -= take;
        if (k < i.allies)
          s.utility += take * 1.25f;
        int eat = min(s.loot[z].cheese, 2 + 2 * (m.belt > 0) - m.cheese);
        m.cheese += eat;
        s.loot[z].cheese -= eat;
        if (!m.armor && s.loot[z].armor) {
          m.armor = 1;
          s.loot[z].armor--;
        }
        if (!m.belt && s.loot[z].belt) {
          m.belt = 1;
          s.loot[z].belt--;
        }
        if (!m.boots && s.loot[z].boots) {
          m.boots = 1;
          s.loot[z].boots--;
        }
      }
    if (i.grid[m.p] == 4) {
      if (k < i.allies)
        s.utility += 1 + 15 * m.coins;
      m.hp = -1;
      m.coins = m.cheese = m.armor = m.belt = m.boots = 0;
      continue;
    }
    m.cd = max(0, m.cd - 1);
    m.imm = max(0, m.imm - 1);
  }
}
// Linear continuation fitted on the four GameEngine turns beyond the horizon.
__device__ float leaf_value(const Input &i, const State &s) {
  if (!i.use_leaf) return 0.f;
  float features[8] = {1.f};
  for (int k=0;k<i.n;k++) {
    const Unit &u=s.u[k];
    if (u.hp<=0) continue;
    if (k>=i.allies) { features[2]++; features[4]+=u.hp*.01f; continue; }
    features[1]++;
    features[3]+=u.hp*.01f;
    features[5]+=u.coins;
    features[6]+=u.cheese;
    for(int z=i.allies;z<i.n;z++) if(s.u[z].hp>0 && dist(u.p,s.u[z].p,i.w)<4) {
      features[7]++;
      break;
    }
  }
  float value=0.f;
  for(int k=0;k<8;k++)value+=features[k]*i.leaf[k];
  return value;
}
__global__ void summarize(Input i, const State *states, Value *values, int n, const float *weights) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n)
    return;
  float sum = 0, worst = 1e20f;
  uint64_t hash = 1469598103934665603ULL;
  for (int scenario = 0; scenario < scenarios; scenario++) {
    auto &s = states[j * scenarios + scenario];
    float value = s.utility + leaf_value(i,s);
    sum += weights ? weights[s.root * scenarios + scenario] * value : value;
    worst = fminf(worst, value);
    const int *words = (const int *)s.u;
    for (int k = 0; k < i.n * 10; k++) {
      hash ^= (unsigned)words[k];
      hash *= 1099511628211ULL;
    }
    for (int k = 0; k < s.nloot; k++) {
      const Item &bag = s.loot[k];
      hash ^= bag.p +
              31 * (bag.coins +
                    31 * (bag.cheese +
                          31 * (bag.armor + 31 * (bag.belt + 31 * bag.boots))));
      hash *= 1099511628211ULL;
    }
  }
  values[j] = {.8f * (weights ? sum : sum / scenarios) + .2f * worst, states[j * scenarios].root,
               hash};
}
extern "C" int gpu_step(void *ctx, int ply, int n, Value *values) {
  auto &w = *(Work *)ctx;
  advance<<<(n * scenarios + 63) / 64, 64>>>(w.in, w.prev, w.next, w.ids, ply,
                                             n);
  TRY(cudaGetLastError());
  summarize<<<(n + 63) / 64, 64>>>(w.in, w.next, w.values, n, w.weights);
  TRY(cudaGetLastError());
  TRY(cudaMemcpy(values, w.values, n * sizeof(Value), cudaMemcpyDeviceToHost));
  return 0;
}
extern "C" int gpu_keep(void *ctx, const int *ids, int n) {
  auto &w = *(Work *)ctx;
  std::swap(w.prev, w.next);
  TRY(cudaMemcpy(w.ids, ids, n * sizeof(int), cudaMemcpyHostToDevice));
  return 0;
}
// Export one passive-opponent transition for differential tests against
// GameEngine.
extern "C" int gpu_debug(const Input *src, int ply, int scenario, Unit *units,
                         Item *items, int *nloot) {
  void *ctx = nullptr;
  int rc = gpu_open(src, 1, &ctx);
  if (!rc) {
    auto &w = *(Work *)ctx;
    State state{};
    Value v{};
    for (int d = 0; d < ply && !rc; d++) {
      rc = gpu_step(ctx, d, 1, &v);
      if (!rc && d + 1 < ply) {
        int zero = 0;
        rc = gpu_keep(ctx, &zero, 1);
      }
    }
    if (!rc)
      rc = cudaMemcpy(&state, w.next + scenario, sizeof(State),
                      cudaMemcpyDeviceToHost);
    if (!rc) {
      std::copy(state.u, state.u + src->n, units);
      *nloot = state.nloot;
      std::copy(state.loot, state.loot + state.nloot, items);
    }
  }
  gpu_close(ctx);
  return rc;
}
