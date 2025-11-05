# algoritmo_gen_mejorado.py
import random
import copy
import time
import matplotlib.pyplot as plt
import blosum

# =================== Datos & utilidades ===================

blosum62 = blosum.BLOSUM(62)

def get_sequences():
    seq1 = "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRDLYDDDDKDRWGKLVVLGAVTQGQKLVVLGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQV"
    seq2 = "MKTLLVAAAVVAGGQGQAEKLVKQLEQKAKELQKQLEQKAKELQKQLEQKAKELQKQLEQKAKELQKQLEQKAGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQKELQKQLGQKAKEL"
    seq3 = "MAVTQGQKLVVLGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFAVVAGGQGQAEKLVKQLEQKAKELQKQLEQKAKELQKQLEQKAKELQKQLEQKAKELQKQLEQKALCVFAIN"
    return [list(seq1), list(seq2), list(seq3)]

def crear_individuo():
    return [row[:] for row in get_sequences()]

def crear_poblacion_inicial(n=10):
    base = crear_individuo()
    return [[row[:] for row in base] for _ in range(n)]

def igualar_longitud_secuencias(individuo, gap='-'):
    max_len = max(len(fila) for fila in individuo)
    return [fila + [gap]*(max_len - len(fila)) for fila in individuo]

def validar_poblacion_sin_gaps(poblacion, originales):
    for individuo in poblacion:
        for seq, seq_orig in zip(individuo, originales):
            seq_sin_gaps = [a for a in seq if a != '-']
            seq_orig_sin_gaps = [a for a in seq_orig if a != '-']
            if seq_sin_gaps != seq_orig_sin_gaps:
                return False
    return True

def print_alineacion(ind):
    for fila in ind:
        print("".join(fila))

# =================== Scoring ===================

def evaluar_individuo_blosum62_flatgap(individuo, gap_penalty=-4):
    # baseline: penalización plana por columna con gap
    score = 0
    n_seqs = len(individuo)
    L = len(individuo[0])
    for col in range(L):
        for i in range(n_seqs):
            for j in range(i+1, n_seqs):
                a = individuo[i][col]
                b = individuo[j][col]
                if a == '-' or b == '-':
                    score += gap_penalty
                else:
                    score += blosum62[a][b]
    return score

def evaluar_individuo_blosum62_affine(individuo, gap_open=-8, gap_extend=-1):
    # mejorado: penalización afín por pares (abrir gap cuesta más que extender)
    score = 0
    n_seqs = len(individuo)
    L = len(individuo[0])
    for i in range(n_seqs):
        for j in range(i+1, n_seqs):
            in_gap = False
            for col in range(L):
                a = individuo[i][col]
                b = individuo[j][col]
                if a == '-' or b == '-':
                    score += gap_extend if in_gap else gap_open
                    in_gap = True
                else:
                    score += blosum62[a][b]
                    in_gap = False
    return score

# =================== Mutación & Cruza ===================

def mutar_individuo(individuo, n_gaps, p):
    nuevo_individuo = []
    for secuencia in individuo:
        sec = secuencia[:]
        if random.random() < p:
            posiciones = set()
            for _ in range(n_gaps):
                pos = random.randint(0, len(sec))
                while pos in posiciones:
                    pos = random.randint(0, len(sec))
                posiciones.add(pos)
                sec.insert(pos, '-')
        nuevo_individuo.append(sec)
    return nuevo_individuo

def mutar_poblacion_simple(poblacion, num_gaps=1, p=0.5):
    return [mutar_individuo(ind, num_gaps, p) for ind in poblacion]

def cruzar_individuos_doble_punto(ind1, ind2):
    hijo1, hijo2 = [], []
    for seq1, seq2 in zip(ind1, ind2):
        aa_indices = [i for i, a in enumerate(seq1) if a != '-']
        if len(aa_indices) < 6:
            hijo1.append(seq1[:]); hijo2.append(seq2[:]); continue
        # cortes sobre aminoácidos reales, segmento >= 5 aa
        intentos = 0
        while True:
            p1, p2 = sorted(random.sample(aa_indices, 2))
            if p2 - p1 >= 5 or intentos > 10:
                break
            intentos += 1

        def cruza(seqA, seqB):
            aaA = [a for a in seqA if a != '-']
            aaB = [a for a in seqB if a != '-']
            nueva = aaA[:p1] + aaB[p1:p2] + aaA[p2:]
            res, idx = [], 0
            for a in seqA:
                if a == '-':
                    res.append('-')
                else:
                    res.append(nueva[idx]); idx += 1
            return res

        hijo1.append(cruza(seq1, seq2))
        hijo2.append(cruza(seq2, seq1))
    return hijo1, hijo2

def cruzar_poblacion_doble_punto(poblacion, mut_n_gaps=1, mut_p=0.8):
    nueva = []
    n = len(poblacion)
    idx = list(range(n)); random.shuffle(idx)
    parejas = [(idx[i], idx[i+1]) for i in range(0, n-1, 2)]
    if n % 2 == 1:
        parejas.append((idx[-1], idx[0]))
    for i1, i2 in parejas:
        p1, p2 = poblacion[i1], poblacion[i2]
        h1, h2 = cruzar_individuos_doble_punto(p1, p2)
        h1 = mutar_individuo(h1, mut_n_gaps, mut_p)
        h2 = mutar_individuo(h2, mut_n_gaps, mut_p)
        nueva += [copy.deepcopy(p1), copy.deepcopy(p2), h1, h2]
    return nueva[:2*len(poblacion)]

# =================== Selección & helpers ===================

def eliminar_peores(poblacion, scores, porcentaje=0.5):
    idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    k = max(1, int(len(poblacion)*porcentaje))
    return [poblacion[i] for i in idx[:k]], [scores[i] for i in idx[:k]]

def torneo_selection(poblacion, scores, k=3, n_out=None):
    if n_out is None:
        n_out = len(poblacion)
    selected = []
    idxs = list(range(len(poblacion)))
    for _ in range(n_out):
        cand = random.sample(idxs, min(k, len(idxs)))
        best = max(cand, key=lambda i: scores[i])
        selected.append(copy.deepcopy(poblacion[best]))
    return selected

def obtener_best(scores, poblacion):
    idx = scores.index(max(scores))
    return copy.deepcopy(poblacion[idx]), scores[idx]

# =================== Runners ===================

def run_baseline(seed=42, pop_size=10, gens=30, keep=0.5):
    random.seed(seed)
    NFE = 0
    originales = get_sequences()

    pop = crear_poblacion_inicial(pop_size)
    pop = mutar_poblacion_simple(pop, num_gaps=1, p=1.0)
    pop = [igualar_longitud_secuencias(ind) for ind in pop]

    scores = [evaluar_individuo_blosum62_flatgap(ind) for ind in pop]
    NFE += len(scores)
    pop, scores = eliminar_peores(pop, scores, porcentaje=keep)

    best_hist = []
    veryBest, fitVeryBest = obtener_best(scores, pop)
    start = time.time()

    for g in range(gens):
        pop = cruzar_poblacion_doble_punto(pop, mut_n_gaps=1, mut_p=0.8)
        pop = [igualar_longitud_secuencias(ind) for ind in pop]
        scores = [evaluar_individuo_blosum62_flatgap(ind) for ind in pop]
        NFE += len(scores)
        pop, scores = eliminar_peores(pop, scores, porcentaje=keep)
        best, fit = obtener_best(scores, pop)
        if fit > fitVeryBest:
            veryBest, fitVeryBest = best, fit
        best_hist.append(fitVeryBest)
        print(f"[Baseline {g+1}/{gens}] best={fitVeryBest}", flush=True)

    elapsed = time.time() - start
    ok = validar_poblacion_sin_gaps(pop, originales)
    return veryBest, fitVeryBest, best_hist, NFE, elapsed, ok

def run_improved(seed=42, pop_size=20, gens=50, keep=0.6,
                 elite_frac=0.1, torneo_k=3,
                 gap_open=-8, gap_extend=-1,
                 mut_n_gaps=1, mut_p_init=0.6, mut_p_min=0.2, mut_p_max=0.95,
                 patience=8, boost=0.15, decay=0.05):
    """
    Mejoras:
    - Selección por torneo + elitismo
    - Mutación adaptativa (sube si no mejora, baja si mejora)
    - Penalización afín de gaps (gap_open/gap_extend)
    """
    random.seed(seed)
    NFE = 0
    originales = get_sequences()

    pop = crear_poblacion_inicial(pop_size)
    pop = mutar_poblacion_simple(pop, num_gaps=1, p=1.0)
    pop = [igualar_longitud_secuencias(ind) for ind in pop]

    def eval_aff(ind): 
        return evaluar_individuo_blosum62_affine(ind, gap_open, gap_extend)

    scores = [eval_aff(ind) for ind in pop]; NFE += len(scores)

    best, fit = obtener_best(scores, pop)
    veryBest, fitVeryBest = best, fit
    best_hist = [fitVeryBest]

    no_improve = 0
    mut_p = mut_p_init
    start = time.time()

    for g in range(gens):
        # elitismo
        elite_k = max(1, int(len(pop)*elite_frac))
        pop_sorted_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        elite = [copy.deepcopy(pop[i]) for i in pop_sorted_idx[:elite_k]]

        # torneo para mating pool
        mating_pool = torneo_selection(pop, scores, k=torneo_k, n_out=len(pop))

        # cruza + mutación
        children = cruzar_poblacion_doble_punto(mating_pool, mut_n_gaps=mut_n_gaps, mut_p=mut_p)
        pop = elite + children
        pop = [igualar_longitud_secuencias(ind) for ind in pop]

        scores = [eval_aff(ind) for ind in pop]; NFE += len(scores)
        pop, scores = eliminar_peores(pop, scores, porcentaje=keep)

        best, fit = obtener_best(scores, pop)
        if fit > fitVeryBest:
            veryBest, fitVeryBest = best, fit
            no_improve = 0
            mut_p = max(mut_p_min, mut_p - decay)  # enfría si mejora
        else:
            no_improve += 1
            if no_improve >= patience:
                mut_p = min(mut_p_max, mut_p + boost)  # explora más
                no_improve = 0

        best_hist.append(fitVeryBest)
        print(f"[Mejorado {g+1}/{gens}] best={fitVeryBest} | mut_p={mut_p:.2f}", flush=True)

    elapsed = time.time() - start
    ok = validar_poblacion_sin_gaps(pop, originales)
    return veryBest, fitVeryBest, best_hist, NFE, elapsed, ok

# =================== Main comparativo ===================

if __name__ == "__main__":
    # Parámetros “rápidos” para que sí veas salida YA
    base_best, base_fit, base_hist, base_nfe, base_time, base_ok = run_baseline(
        seed=42, pop_size=8, gens=15, keep=0.5
    )
    imp_best, imp_fit, imp_hist, imp_nfe, imp_time, imp_ok = run_improved(
        seed=42, pop_size=16, gens=30, keep=0.6, elite_frac=0.1, torneo_k=3,
        gap_open=-8, gap_extend=-1, mut_n_gaps=1, mut_p_init=0.6
    )

    print("\n=== RESULTADOS ===")
    print(f"Baseline -> best fitness: {base_fit} | NFE: {base_nfe} | time: {base_time:.2f}s | integridad: {base_ok}")
    print(f"Mejorado -> best fitness: {imp_fit} | NFE: {imp_nfe} | time: {imp_time:.2f}s | integridad: {imp_ok}")

    print("\nMejor alineación (MEJORADO):")
    print_alineacion(imp_best)

    # Gráfica comparación
    m = max(len(base_hist), len(imp_hist))
    def pad(x): 
        return x + [x[-1]]*(m - len(x))
    base_y = pad(base_hist); imp_y = pad(imp_hist)
    plt.figure()
    plt.plot(range(1, m+1), base_y, label="Original")
    plt.plot(range(1, m+1), imp_y, label="Mejorado")
    plt.xlabel("Generaciones")
    plt.ylabel("Mejor fitness acumulado")
    plt.title("GA MSA: Original vs Mejorado")
    plt.legend()
    plt.tight_layout()
    print("Guardando gráfica…", flush=True)
    plt.savefig("comparison.png")
    print("Abriendo ventana de la gráfica…", flush=True)
    plt.show()
    print("Listo: comparison.png", flush=True)
