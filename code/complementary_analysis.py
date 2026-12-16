#!/usr/bin/env python3
"""Analises complementares (conferencia de 16/12/2026). Nao altera analise_pro.py.
Entrada: zip historico pseudonimizado. Usa apenas caso, terapeuta, data/hora, mascara de etapas
e genero (somente descricao da amostra, por caso). Saida: JSON agregado, sem registros individuais.
Uso: python analise_complementar.py --input ARQUIVO.zip --output PASTA
"""
import argparse, csv, io, zipfile, json, itertools, platform
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
import numpy as np
SEED = 20261216
PHASES = [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9], [10, 11]]

def load(path):
    z = zipfile.ZipFile(path)
    f = io.TextIOWrapper(z.open('02_BASE_ANALITICA_DESIDENTIFICADA/sessoes_unicas_desidentificadas.csv'), encoding='utf-8-sig')
    by = defaultdict(list); gender = {}
    for r in csv.DictReader(f):
        by[r['case_id']].append((datetime.fromisoformat(r['datetime_iso']), r['therapist_id'], int(r['stage_mask_decimal'])))
        gender.setdefault(r['case_id'], (r.get('gender_raw') or '').strip().lower())
    for v in by.values(): v.sort()
    return by, gender

def per_case(by):
    Ws, th, mt = [], [], []
    for c, v in by.items():
        W = np.zeros((12, 12), dtype=np.int64); su = pr = n = 0
        for (_, _, a), (_, _, b) in zip(v, v[1:]):
            act = [i for i in range(12) if a >> i & 1]
            new = [j for j in range(12) if (b >> j & 1) and not (a >> j & 1)]
            for i in act:
                for j in new: W[i, j] += 1
                if 0 < i < 11 and not (a >> (i - 1) & 1) and not (a >> (i + 1) & 1):
                    n += 1; su += b >> (i + 1) & 1; pr += b >> (i - 1) & 1
        Ws.append(W); th.append(v[0][1]); mt.append((su, pr, n))
    return np.array(Ws), np.array(th), np.array(mt)

def exact_distribution(W):
    """Distribuicao exata do custo sobre as 12! ordens, por programacao dinamica em subconjuntos.
    custo*soma(W) = soma, sobre os 11 prefixos da ordem, do corte entre prefixo e complemento."""
    Ws = W + W.T
    cut = np.zeros(4096, dtype=np.int64)
    for m in range(4096):
        ins = [i for i in range(12) if m >> i & 1]; out = [j for j in range(12) if not m >> j & 1]
        cut[m] = Ws[np.ix_(ins, out)].sum() if ins and out else 0
    layer = {0: {0: 1}}
    for k in range(1, 13):
        nxt = defaultdict(lambda: defaultdict(int))
        for m, dist in layer.items():
            for v in range(12):
                if m >> v & 1: continue
                m2 = m | (1 << v); c2 = int(cut[m2]); d = nxt[m2]
                for c, cnt in dist.items(): d[c + c2] += cnt
        layer = nxt
    dist = layer[4095]
    canon = int(sum(cut[(1 << k) - 1] for k in range(1, 13)))
    return dist, canon

def cost(W, order=None):
    pos = np.arange(12) if order is None else np.argsort(order)
    D = np.abs(pos[:, None] - pos[None, :])
    return float((W * D).sum() / W.sum())

def main():
    p = argparse.ArgumentParser(); p.add_argument('--input', type=Path, required=True); p.add_argument('--output', type=Path, required=True); p.add_argument('--bootstraps', type=int, default=5000); a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    by, gender = load(a.input); Ws, th, mt = per_case(by); W = Ws.sum(0); S = int(W.sum()); N = len(Ws)
    R = dict(seed=SEED, software=dict(python=platform.python_version(), numpy=np.__version__), cases=N, new_activations=S)
    # 1. enumeracao exata
    dist, canon = exact_distribution(W)
    total = sum(dist.values()); le = sum(c for k, c in dist.items() if k <= canon); lt = sum(c for k, c in dist.items() if k < canon)
    best = min(dist); mean = sum(k * c for k, c in dist.items()) / total / S
    R['exact_enumeration'] = dict(orders=total, canonical_cost=canon / S, orders_lower_or_equal=le, orders_strictly_lower=lt, p_exact=le / total, mean_cost=mean, relative_reduction=1 - (canon / S) / mean, minimum_cost=best / S, orders_at_minimum=dist[best])
    # 2. ordens que preservam as fases
    wp = np.array([cost(W, list(p1) + list(p2) + list(p3) + list(p4)) for p1 in itertools.permutations(PHASES[0]) for p2 in itertools.permutations(PHASES[1]) for p3 in itertools.permutations(PHASES[2]) for p4 in itertools.permutations(PHASES[3])])
    cc = cost(W)
    R['within_phase'] = dict(orders=len(wp), canonical_rank=int((wp <= cc + 1e-12).sum()), p_exact=float((wp <= cc + 1e-12).mean()), mean_cost=float(wp.mean()), minimum_cost=float(wp.min()))
    # 3. ordem das quatro fases (custo colapsado 4x4)
    ph = np.repeat(np.arange(4), [3, 3, 4, 2]); P = np.zeros((4, 4))
    for i in range(12):
        for j in range(12): P[ph[i], ph[j]] += W[i, j]
    pc = sorted((sum(P[i, j] * abs(o.index(i) - o.index(j)) for i in range(4) for j in range(4)) / P.sum(), o) for o in itertools.permutations(range(4)))
    cph = [c for c, o in pc if o == (0, 1, 2, 3)][0]
    R['phase_order'] = dict(orders=24, canonical_cost=cph, orders_lower_or_equal=sum(c <= cph + 1e-12 for c, _ in pc), p_exact=sum(c <= cph + 1e-12 for c, _ in pc) / 24, within_phase_share_of_new_activations=float(np.trace(P) / P.sum()))
    # 4. direcao bruta das novas ativacoes
    R['new_activation_direction'] = dict(later=int(np.triu(W, 1).sum()), earlier=int(np.tril(W, -1).sum()), adjacent_next=int(np.trace(W, 1)), adjacent_previous=int(np.trace(W, -1)))
    # 5. bootstraps por caso e por terapeuta
    rng = np.random.default_rng(SEED); D = np.abs(np.arange(12)[:, None] - np.arange(12)[None, :]); B = a.bootstraps
    def stats(ix):
        w = Ws[ix].sum(0); m = mt[ix].sum(0)
        return ((w * D).sum() / w.sum() if w.sum() else np.nan, (m[0] - m[1]) / m[2] if m[2] else np.nan)
    cb = np.array([stats(rng.integers(N, size=N)) for _ in range(B)])
    T = sorted(set(th)); idx = {t: np.flatnonzero(th == t) for t in T}
    tb = np.array([stats(np.concatenate([idx[t] for t in rng.choice(T, size=len(T))])) for _ in range(B)])
    q = lambda x: np.nanquantile(x, [.025, .975]).tolist()
    R['bootstrap'] = dict(replicates=B, case=dict(cost_ci95=q(cb[:, 0]), cost_max=float(np.nanmax(cb[:, 0])), matched_rd_ci95=q(cb[:, 1])), therapist=dict(clusters=len(T), cost_ci95=q(tb[:, 0]), cost_max=float(np.nanmax(tb[:, 0])), share_cost_at_or_above_random_mean=float(np.nanmean(tb[:, 0] >= 13 / 3)), matched_rd_ci95=q(tb[:, 1]), share_rd_at_or_below_zero=float(np.nanmean(tb[:, 1] <= 0))))
    # 6. concentracao por terapeuta (agregada)
    pairs = Counter()
    for v in by.values():
        for x, y in zip(v, v[1:]):
            if x[1] == y[1]: pairs[x[1]] += 1
    pv = sorted(pairs.values(), reverse=True); tot = sum(pv)
    R['therapist_concentration'] = dict(therapists_with_pairs=len(pv), largest_share=pv[0] / tot, top3_share=sum(pv[:3]) / tot, median_pairs=float(np.median(pv)))
    # 7. genero por caso (descricao da amostra)
    def norm(g): return 'female' if g.startswith('f') else 'male' if g.startswith('m') else 'not recorded' if g in ('', 'nan', 'none') else 'other'
    R['gender_by_case'] = dict(Counter(norm(g) for g in gender.values()))
    (a.output / 'resultados_complementares.json').write_text(json.dumps(R, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, 'item') else str(o)), encoding='utf-8')
    print(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
if __name__ == '__main__': main()
