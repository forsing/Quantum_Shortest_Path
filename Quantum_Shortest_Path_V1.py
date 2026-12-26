# Quantum_Shortest_Path 



# ======================================================================
# Quantum_Shortest_Path_V1.py
# ======================================================================
#
# Quantum Shortest Path V1
#
# Directed Seven-Level Graph
# Contextual Quantum Edge Memory
# Direct and Indirect Path Interference
# Qiskit Controlled Rotations
# Second-Order Transition Costs
# Dijkstra Exact Global MAP
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro | 16 GB RAM
#
# Lokalna kvantna simulacija.
# Bez klasicnog ML regresora.
# Bez klasifikatora.
# Bez slucajnog generisanja kombinacija.
# Bez Statevector -> 7 x 39 projekcije.
#
# ======================================================================


import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import math
import random
import heapq
import re

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


# ======================================================================
# REPRODUKTIVNOST
# ======================================================================

random.seed(39)
np.random.seed(39)


# ======================================================================
# CSV
# ======================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# ======================================================================
# KONFIGURACIJA
# ======================================================================

N = 39
K = 7

TOTAL = math.comb(N, K)

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15

MAX_RUN = 4

DETAILS = False

TOL = 1.0e-10

LINE = "=" * 66


# ======================================================================
# PARAMETRI KVANTNOG MODELA
# ======================================================================

@dataclass(frozen=True)
class Parameters:

    angle: float
    phase: float
    strength: float
    memory_scale: float


PARAMETERS = (

    Parameters(0.65, 0.65, 0.25, 8.0),
    Parameters(0.65, 1.10, 0.50, 16.0),

    Parameters(1.00, 0.85, 0.25, 8.0),
    Parameters(1.00, 1.35, 0.50, 16.0),

    Parameters(1.35, 1.10, 0.35, 8.0),
    Parameters(1.35, 1.60, 0.65, 24.0),

    Parameters(1.70, 0.90, 0.35, 16.0),
    Parameters(1.70, 1.70, 0.65, 32.0),

    Parameters(2.00, 1.25, 0.45, 16.0),
    Parameters(2.00, 2.00, 0.75, 32.0),

)


# ======================================================================
# POMOCNE FUNKCIJE
# ======================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def format_numbers(numbers):

    return " ".join(
        f"{int(x):02d}"
        for x in numbers
    )


def longest_run(numbers):

    numbers = tuple(
        sorted(int(x) for x in numbers)
    )

    if not numbers:
        return 0

    maximum = 1
    current = 1

    for previous, following in zip(
        numbers,
        numbers[1:]
    ):

        if following == previous + 1:
            current += 1
        else:
            current = 1

        maximum = max(
            maximum,
            current
        )

    return maximum


def check_probability(value):

    value = float(value)

    require(
        math.isfinite(value),
        "Verovatnoca nije konacna."
    )

    require(
        0.0 < value <= 1.0 + TOL,
        "Verovatnoca je van dozvoljenog intervala."
    )

    return value


# ======================================================================
# UCITAVANJE CSV
# ======================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig"
    ) as handle:

        for line_number, line in enumerate(
            handle,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            tokens = [
                token
                for token in re.split(
                    r"[,;\s]+",
                    line
                )
                if token
            ]

            if len(tokens) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekujem tacno {K} brojeva."
                )

            try:

                numbers = [
                    int(token)
                    for token in tokens
                ]

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan ceo broj."
                ) from error

            if len(set(numbers)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan intervala 1-39."
                )

            rows.append(
                sorted(x - 1 for x in numbers)
            )

    require(
        len(rows) >= 100,
        f"{path.name}: nedovoljno istorijskih kola."
    )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def incidence_matrix(draws, n):

    matrix = np.zeros(
        (len(draws), n),
        dtype=np.int8
    )

    matrix[
        np.arange(len(draws))[:, None],
        draws
    ] = 1

    require(
        np.all(
            matrix.sum(axis=1)
            == draws.shape[1]
        ),
        "Neispravna istorijska matrica."
    )

    return matrix


# ======================================================================
# KVANTNO KODIRANJE MEMORIJE GRANE
# ======================================================================
#
# Dva elementarna kvantna stanja:
#
# |u0> = |0>
#
# |u1> = RY(pi/2)|0>
#
# Memorija grane je mesano kvantno stanje:
#
# rho = (1-p)|u0><u0| + p|u1><u1|
#
# p se azurira iz prethodno poznatih rezultata.
#
# Stanja nisu medjusobno ortogonalna.
#
# Za efikasnost cuvamo koeficijent mesavine.
# Qiskit formira amplitude i vrsi interferenciju.
#
# ======================================================================

@lru_cache(maxsize=None)
def elementary_memory_state(event):

    event = int(event)

    require(
        event in (0, 1),
        "Neispravan elementarni dogadjaj."
    )

    circuit = QuantumCircuit(1)

    if event == 1:

        circuit.ry(
            math.pi / 2.0,
            0
        )

    amplitude = np.asarray(
        Statevector.from_instruction(
            circuit
        ).data,
        dtype=np.complex128
    )

    norm = float(
        np.vdot(
            amplitude,
            amplitude
        ).real
    )

    require(
        abs(norm - 1.0) < TOL,
        "Elementarno kvantno stanje nije normalizovano."
    )

    amplitude.setflags(
        write=False
    )

    return amplitude


def memory_density(p):

    p = float(p)

    require(
        -TOL <= p <= 1.0 + TOL,
        "Neispravna mesavina kvantne memorije."
    )

    zero = elementary_memory_state(0)
    one = elementary_memory_state(1)

    return (
        (1.0 - p)
        * np.outer(zero, zero.conj())
        +
        p
        * np.outer(one, one.conj())
    )


# ======================================================================
# QISKIT PATH INTERFERENCE
# ======================================================================
#
# q0 = kubit putanje
# q1 = direktna grana A -> C
# q2 = prva posredna grana A -> B
# q3 = druga posredna grana B -> C
#
# U prethodna dva izabrana broja:
#
# A = pretposlednji broj
# B = poslednji broj
# C = novi kandidat
#
# Direktna putanja:
#
# A -----------------> C
#
# Posredna putanja:
#
# A ------> B -------> C
#
# H na kubitu putanje formira superpoziciju.
#
# Kontrolisane rotacije primenjuju razlicite
# operacije na direktnu i posrednu putanju.
#
# Poslednji H objedinjuje amplitude putanja.
#
# ======================================================================

def path_interference_circuit(
    direct_event,
    first_event,
    second_event,
    angle,
    phase,
    initial_step=False
):

    circuit = QuantumCircuit(4)

    # Priprema elementarnih memorija.

    if direct_event:

        circuit.ry(
            math.pi / 2.0,
            1
        )

    if first_event:

        circuit.ry(
            math.pi / 2.0,
            2
        )

    if second_event:

        circuit.ry(
            math.pi / 2.0,
            3
        )

    # Superpozicija putanja.

    circuit.h(0)

    # Referentna relativna faza.

    circuit.p(
        float(phase),
        0
    )

    # --------------------------------------------------------------
    # Direktna putanja, aktivna za q0 = 0.
    # --------------------------------------------------------------

    circuit.x(0)

    circuit.crx(
        float(angle),
        0,
        1
    )

    circuit.crz(
        float(angle / 3.0),
        0,
        1
    )

    circuit.x(0)

    # --------------------------------------------------------------
    # Posredna putanja, aktivna za q0 = 1.
    # --------------------------------------------------------------

    if not initial_step:

        circuit.crx(
            float(-0.75 * angle),
            0,
            2
        )

        circuit.crz(
            float(0.50 * angle),
            0,
            2
        )

        circuit.crx(
            float(-angle),
            0,
            3
        )

        circuit.crz(
            float(-angle / 3.0),
            0,
            3
        )

    # Interferencija dve putanje.

    circuit.h(0)

    return circuit


def quantum_path_expectation(
    direct_event,
    first_event,
    second_event,
    angle,
    phase,
    initial_step=False
):

    circuit = path_interference_circuit(
        direct_event=direct_event,
        first_event=first_event,
        second_event=second_event,
        angle=angle,
        phase=phase,
        initial_step=initial_step
    )

    state = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        state.data,
        dtype=np.complex128
    )

    probabilities = (
        np.abs(amplitudes) ** 2
    )

    require(
        abs(
            float(probabilities.sum())
            - 1.0
        ) < TOL,
        "Qiskit interferencija nije normalizovana."
    )

    # Qiskit little-endian.
    # q0 = 0 za parne indekse.

    probability_zero = float(
        probabilities[0::2].sum()
    )

    probability_one = float(
        probabilities[1::2].sum()
    )

    expectation = (
        probability_zero
        - probability_one
    )

    require(
        -1.0 - TOL <= expectation <= 1.0 + TOL,
        "Neispravno kvantno ocekivanje."
    )

    return expectation


# ======================================================================
# TACAN QISKIT TRANSFER ZA MESANA STANJA
# ======================================================================
#
# Za tri kvantne memorije:
#
# rho_D tensor rho_A tensor rho_B
#
# Postoji osam elementarnih clanova mesavine.
#
# Qiskit izracunava amplitudu svakog clana.
#
# Linearnost Bornovog pravila omogucava da se
# kasnija merenja racunaju tacno preko ove tabele.
#
# Ne postoji dodatni ML sloj.
#
# ======================================================================

@dataclass(frozen=True)
class QuantumKernel:

    initial: tuple
    coefficients: tuple
    table: tuple


@lru_cache(maxsize=None)
def build_quantum_kernel(
    angle,
    phase
):

    table = np.zeros(
        (2, 2, 2),
        dtype=np.float64
    )

    for d, a, b in product(
        (0, 1),
        repeat=3
    ):

        table[d, a, b] = (
            quantum_path_expectation(
                direct_event=d,
                first_event=a,
                second_event=b,
                angle=angle,
                phase=phase,
                initial_step=False
            )
        )

    initial_zero = quantum_path_expectation(
        0,
        0,
        0,
        angle,
        phase,
        True
    )

    initial_one = quantum_path_expectation(
        1,
        0,
        0,
        angle,
        phase,
        True
    )

    # Multilinearna ekspanzija tacne
    # kvantne mesavine tri memorije.

    c000 = table[0, 0, 0]

    c100 = (
        table[1, 0, 0]
        - c000
    )

    c010 = (
        table[0, 1, 0]
        - c000
    )

    c001 = (
        table[0, 0, 1]
        - c000
    )

    c110 = (
        table[1, 1, 0]
        - table[1, 0, 0]
        - table[0, 1, 0]
        + c000
    )

    c101 = (
        table[1, 0, 1]
        - table[1, 0, 0]
        - table[0, 0, 1]
        + c000
    )

    c011 = (
        table[0, 1, 1]
        - table[0, 1, 0]
        - table[0, 0, 1]
        + c000
    )

    c111 = (
        table[1, 1, 1]
        - table[1, 1, 0]
        - table[1, 0, 1]
        - table[0, 1, 1]
        + table[1, 0, 0]
        + table[0, 1, 0]
        + table[0, 0, 1]
        - c000
    )

    return QuantumKernel(
        initial=(
            float(initial_zero),
            float(initial_one - initial_zero)
        ),
        coefficients=(
            float(c000),
            float(c100),
            float(c010),
            float(c001),
            float(c110),
            float(c101),
            float(c011),
            float(c111)
        ),
        table=tuple(
            float(x)
            for x in table.ravel()
        )
    )


def mixed_quantum_signal(
    direct,
    first,
    second,
    kernel,
    initial=False
):

    if initial:

        c0, c1 = kernel.initial

        result = (
            c0 + c1 * direct
        )

    else:

        (
            c000,
            c100,
            c010,
            c001,
            c110,
            c101,
            c011,
            c111
        ) = kernel.coefficients

        result = (
            c000
            + c100 * direct
            + c010 * first
            + c001 * second
            + c110 * direct * first
            + c101 * direct * second
            + c011 * first * second
            + c111 * direct * first * second
        )

    return result


# ======================================================================
# ADAPTIVNA MEMORIJA USMERENIH GRANA
# ======================================================================
#
# Za svaki usmereni prelaz i -> j postoji
# poseban skup memorijskih stanja.
#
# Kontekst se izvodi iz prethodnog kola:
#
# 0 = oba broja odsutna
# 1 = samo odredisni broj prisutan
# 2 = samo izvorni broj prisutan
# 3 = oba broja prisutna
#
# Dodatni pocetni cvor START povezan je
# sa svakim brojem.
#
# Za poznati rezultat azuriraju se stanja
# onih izvora koji pripadaju rezultatu.
#
# Memorija uci uslovnu pojavu narednog
# clana kombinacije za dati kontekst.
#
# ======================================================================

class QuantumEdgeMemory:

    def __init__(self, n):

        self.n = int(n)

        self.start = self.n

        self.sources = self.n + 1

        self.exposure = np.zeros(
            (4, self.sources, self.n),
            dtype=np.float64
        )

        self.hits = np.zeros_like(
            self.exposure
        )

        self.global_exposure = np.zeros(
            (self.sources, self.n),
            dtype=np.float64
        )

        self.global_hits = np.zeros_like(
            self.global_exposure
        )

        self.previous = np.zeros(
            self.sources,
            dtype=np.int8
        )

        self.count = 0

    def current_context(self):

        source_status = (
            self.previous[:, None]
        )

        destination_status = (
            self.previous[None, :self.n]
        )

        context = (
            2 * source_status
            + destination_status
        )

        return context.astype(
            np.int8
        )

    def snapshot(self):

        context = self.current_context()

        sources = np.arange(
            self.sources
        )[:, None]

        destinations = np.arange(
            self.n
        )[None, :]

        observed = self.exposure[
            context,
            sources,
            destinations
        ]

        successful = self.hits[
            context,
            sources,
            destinations
        ]

        pooled = np.divide(
            self.global_hits,
            self.global_exposure,
            out=np.zeros_like(
                self.global_hits
            ),
            where=(
                self.global_exposure > 0.0
            )
        )

        # Ako konkretna grana jos nema iskustva,
        # koristi se memorija pocetnog cvora
        # za isto odrediste.

        pooled = np.where(
            self.global_exposure > 0.0,
            pooled,
            pooled[self.start][None, :]
        )

        return (
            successful.copy(),
            observed.copy(),
            pooled.copy()
        )

    def update(self, draw):

        draw = np.asarray(
            draw,
            dtype=np.int64
        )

        require(
            len(np.unique(draw)) == len(draw),
            "Duplikati pri azuriranju memorije."
        )

        result = np.zeros(
            self.n,
            dtype=np.float64
        )

        result[draw] = 1.0

        active_sources = np.concatenate(
            (
                draw,
                np.asarray(
                    [self.start],
                    dtype=np.int64
                )
            )
        )

        source_index = (
            active_sources[:, None]
        )

        destination_index = (
            np.arange(self.n)[None, :]
        )

        context = (
            2 * self.previous[active_sources, None]
            +
            self.previous[None, :self.n]
        ).astype(
            np.int8
        )

        self.exposure[
            context,
            source_index,
            destination_index
        ] += 1.0

        self.hits[
            context,
            source_index,
            destination_index
        ] += result[None, :]

        self.global_exposure[
            active_sources,
            :
        ] += 1.0

        self.global_hits[
            active_sources,
            :
        ] += result[None, :]

        self.previous.fill(0)

        self.previous[draw] = 1

        self.count += 1


# ======================================================================
# KOMPRESOVANA KVANTNA MEMORIJA
# ======================================================================
#
# Uslovna memorija se povezuje sa ukupnom
# memorijom iste grane.
#
# rho = (hits + scale * pooled) / (count + scale)
#
# Pooled stanje nauceno je samo iz proslih kola.
#
# scale bira hronoloska validacija.
#
# ======================================================================

def memory_probability(
    hits,
    exposure,
    pooled,
    scale
):

    result = (
        hits + scale * pooled
    ) / (
        exposure + scale
    )

    return result


def final_memory_matrix(
    memory,
    scale
):

    hits, exposure, pooled = (
        memory.snapshot()
    )

    result = memory_probability(
        hits,
        exposure,
        pooled,
        scale
    )

    require(
        np.all(np.isfinite(result)),
        "Kvantna memorija sadrzi NaN ili Inf."
    )

    require(
        np.all(result >= -TOL)
        and np.all(result <= 1.0 + TOL),
        "Kvantna memorija je van granica."
    )

    return result


# ======================================================================
# GEOMETRIJA USMERENOG GRAFA
# ======================================================================
#
# Svaka kombinacija ima jedinstvenu rastucu
# putanju:
#
# START -> s1 -> s2 -> ... -> s7
#
# Kandidati moraju ostaviti dovoljno brojeva
# za preostale nivoe.
#
# Broj nastavaka posle izbora kandidata c:
#
# C(n-c-1, k-step-1)
#
# Kombinatorna mnogostrukost sprecava
# privilegovanje grana sa malo nastavaka.
#
# ======================================================================

@lru_cache(maxsize=None)
def graph_geometry(
    n,
    k,
    step,
    previous
):

    n = int(n)
    k = int(k)

    step = int(step)
    previous = int(previous)

    require(
        0 <= step < k,
        "Neispravan nivo grafa."
    )

    lower = (
        0
        if previous == n
        else previous + 1
    )

    upper = (
        n - (k - step)
    )

    require(
        lower <= upper,
        "Putanja nema dovoljno nastavaka."
    )

    candidates = np.arange(
        lower,
        upper + 1,
        dtype=np.int16
    )

    remaining = (
        k - step - 1
    )

    multiplicities = np.asarray(
        [
            math.comb(
                n - int(candidate) - 1,
                remaining
            )
            for candidate in candidates
        ],
        dtype=np.float64
    )

    require(
        np.all(multiplicities > 0.0),
        "Neispravna mnogostrukost grafa."
    )

    expected = math.comb(
        n - lower,
        k - step
    )

    require(
        int(multiplicities.sum()) == expected,
        "Neispravan broj nastavaka putanje."
    )

    candidates.setflags(
        write=False
    )

    multiplicities.setflags(
        write=False
    )

    return (
        candidates,
        multiplicities
    )


# ======================================================================
# ISTORIJSKI UZORCI PRELAZA
# ======================================================================

@dataclass
class HistoricalTransitions:

    direct_hits: np.ndarray
    direct_exposure: np.ndarray
    direct_pooled: np.ndarray

    first_hits: np.ndarray
    first_exposure: np.ndarray
    first_pooled: np.ndarray

    second_hits: np.ndarray
    second_exposure: np.ndarray
    second_pooled: np.ndarray

    multiplicities: np.ndarray

    initial: np.ndarray

    observed: np.ndarray

    offsets: np.ndarray

    rounds: int


def prepare_transitions(
    draws,
    n,
    k,
    start,
    stop
):

    require(
        1 <= start < stop <= len(draws),
        "Neispravan interval istorijskih prelaza."
    )

    memory = QuantumEdgeMemory(
        n
    )

    direct_hits = []
    direct_exposure = []
    direct_pooled = []

    first_hits = []
    first_exposure = []
    first_pooled = []

    second_hits = []
    second_exposure = []
    second_pooled = []

    multiplicities = []

    initial = []

    observed = []

    offsets = [0]

    for t in range(stop):

        draw = draws[t]

        if t >= start:

            # Memorija je formirana bez rezultata t.

            hits, exposure, pooled = (
                memory.snapshot()
            )

            a = n
            b = n

            for step in range(k):

                candidates, counts = graph_geometry(
                    n,
                    k,
                    step,
                    b
                )

                length = len(candidates)

                # Direktna grana A -> C.

                direct_hits.append(
                    hits[a, candidates]
                )

                direct_exposure.append(
                    exposure[a, candidates]
                )

                direct_pooled.append(
                    pooled[a, candidates]
                )

                # Posredna putanja A -> B -> C.

                if step == 0:

                    first_hits.append(
                        np.zeros(length)
                    )

                    first_exposure.append(
                        np.zeros(length)
                    )

                    first_pooled.append(
                        np.zeros(length)
                    )

                    second_hits.append(
                        np.zeros(length)
                    )

                    second_exposure.append(
                        np.zeros(length)
                    )

                    second_pooled.append(
                        np.zeros(length)
                    )

                else:

                    first_hits.append(
                        np.full(
                            length,
                            hits[a, b]
                        )
                    )

                    first_exposure.append(
                        np.full(
                            length,
                            exposure[a, b]
                        )
                    )

                    first_pooled.append(
                        np.full(
                            length,
                            pooled[a, b]
                        )
                    )

                    second_hits.append(
                        hits[b, candidates]
                    )

                    second_exposure.append(
                        exposure[b, candidates]
                    )

                    second_pooled.append(
                        pooled[b, candidates]
                    )

                multiplicities.append(
                    counts
                )

                initial.append(
                    np.full(
                        length,
                        step == 0,
                        dtype=bool
                    )
                )

                target = int(
                    draw[step]
                )

                target_position = (
                    target - int(candidates[0])
                )

                require(
                    0 <= target_position < length,
                    "Istorijska putanja nije validna."
                )

                require(
                    int(candidates[target_position])
                    == target,
                    "Pogresan istorijski kandidat."
                )

                observed.append(
                    offsets[-1]
                    + target_position
                )

                offsets.append(
                    offsets[-1] + length
                )

                a, b = (
                    b,
                    target
                )

        # Tek nakon evaluacionog konteksta
        # rezultat ulazi u memoriju.

        memory.update(draw)

    rounds = stop - start

    require(
        len(observed) == rounds * k,
        "Nisu pripremljeni svi nivoi istorijskih putanja."
    )

    result = HistoricalTransitions(
        direct_hits=np.concatenate(
            direct_hits
        ),

        direct_exposure=np.concatenate(
            direct_exposure
        ),

        direct_pooled=np.concatenate(
            direct_pooled
        ),

        first_hits=np.concatenate(
            first_hits
        ),

        first_exposure=np.concatenate(
            first_exposure
        ),

        first_pooled=np.concatenate(
            first_pooled
        ),

        second_hits=np.concatenate(
            second_hits
        ),

        second_exposure=np.concatenate(
            second_exposure
        ),

        second_pooled=np.concatenate(
            second_pooled
        ),

        multiplicities=np.concatenate(
            multiplicities
        ),

        initial=np.concatenate(
            initial
        ),

        observed=np.asarray(
            observed,
            dtype=np.int64
        ),

        offsets=np.asarray(
            offsets,
            dtype=np.int64
        ),

        rounds=rounds
    )

    require(
        result.offsets[-1]
        == len(result.multiplicities),
        "Neispravna kompresija istorijskih grana."
    )

    require(
        memory.count == stop,
        "Nepotpuna istorijska memorija."
    )

    return (
        result,
        memory
    )


# ======================================================================
# HRONOLOSKI NEGATIVE LOG LIKELIHOOD
# ======================================================================
#
# q = kvantno ocekivanje interferencije.
#
# Nenormalizovana masa prelaza:
#
# M(c) = broj_nastavaka(c) * (1 + strength*q)
#
# P(c|A,B,H) = M(c) / sum_j M(j)
#
# P(S|H) = proizvod sedam uslovnih verovatnoca.
#
# ======================================================================

def evaluate_transitions(
    transitions,
    parameters
):

    kernel = build_quantum_kernel(
        parameters.angle,
        parameters.phase
    )

    scale = parameters.memory_scale

    direct = memory_probability(
        transitions.direct_hits,
        transitions.direct_exposure,
        transitions.direct_pooled,
        scale
    )

    first = memory_probability(
        transitions.first_hits,
        transitions.first_exposure,
        transitions.first_pooled,
        scale
    )

    second = memory_probability(
        transitions.second_hits,
        transitions.second_exposure,
        transitions.second_pooled,
        scale
    )

    signal = mixed_quantum_signal(
        direct,
        first,
        second,
        kernel,
        initial=False
    )

    initial_mask = transitions.initial

    signal[initial_mask] = (
        mixed_quantum_signal(
            direct[initial_mask],
            0.0,
            0.0,
            kernel,
            initial=True
        )
    )

    require(
        np.all(np.isfinite(signal)),
        "Istorijski kvantni signal nije konacan."
    )

    require(
        np.all(
            np.abs(signal)
            <= 1.0 + TOL
        ),
        "Istorijski kvantni signal je van granica."
    )

    masses = (
        transitions.multiplicities
        *
        (
            1.0
            + parameters.strength
            * signal
        )
    )

    require(
        np.all(masses > 0.0),
        "Nepozitivna masa prelaza."
    )

    denominators = np.add.reduceat(
        masses,
        transitions.offsets[:-1]
    )

    probabilities = (
        masses[transitions.observed]
        /
        denominators
    )

    require(
        np.all(np.isfinite(probabilities)),
        "Neispravna istorijska verovatnoca."
    )

    require(
        np.all(probabilities > 0.0)
        and np.all(probabilities <= 1.0 + TOL),
        "Verovatnoca prelaza je van granica."
    )

    nll = (
        -np.log(probabilities).sum()
        /
        transitions.rounds
    )

    require(
        math.isfinite(float(nll)),
        "NLL nije konacan."
    )

    return float(nll)


# ======================================================================
# HRONOLOSKA VALIDACIJA
# ======================================================================

def choose_parameters(
    validation
):

    best_parameters = None
    best_loss = math.inf

    for parameters in PARAMETERS:

        loss = evaluate_transitions(
            validation,
            parameters
        )

        if DETAILS:

            print(
                "PARAM",
                parameters,
                f"NLL {loss:.8f}"
            )

        if loss < best_loss:

            best_parameters = parameters
            best_loss = loss

    require(
        best_parameters is not None,
        "Nije izabran kvantni model."
    )

    return (
        best_parameters,
        best_loss
    )


# ======================================================================
# NEXT KVANTNI GRAF
# ======================================================================

@dataclass
class EdgeDistribution:

    candidates: np.ndarray

    probabilities: np.ndarray

    costs: np.ndarray

    signal: np.ndarray


class QuantumRouteGraph:

    def __init__(
        self,
        memory,
        parameters,
        k
    ):

        self.n = memory.n
        self.k = int(k)

        self.start = self.n

        self.parameters = parameters

        self.kernel = build_quantum_kernel(
            parameters.angle,
            parameters.phase
        )

        self.edge_memory = final_memory_matrix(
            memory,
            parameters.memory_scale
        )

        self.cache = {}

    def edges(
        self,
        step,
        a,
        b
    ):

        key = (
            int(step),
            int(a),
            int(b)
        )

        if key in self.cache:
            return self.cache[key]

        candidates, multiplicities = graph_geometry(
            self.n,
            self.k,
            step,
            b
        )

        direct = self.edge_memory[
            a,
            candidates
        ]

        if step == 0:

            signal = mixed_quantum_signal(
                direct,
                0.0,
                0.0,
                self.kernel,
                initial=True
            )

        else:

            first = float(
                self.edge_memory[a, b]
            )

            second = self.edge_memory[
                b,
                candidates
            ]

            signal = mixed_quantum_signal(
                direct,
                first,
                second,
                self.kernel,
                initial=False
            )

        signal = np.asarray(
            signal,
            dtype=np.float64
        )

        require(
            np.all(np.isfinite(signal)),
            "NEXT kvantni signal nije konacan."
        )

        require(
            np.all(
                np.abs(signal)
                <= 1.0 + TOL
            ),
            "NEXT kvantni signal je van granica."
        )

        masses = (
            multiplicities
            *
            (
                1.0
                + self.parameters.strength
                * signal
            )
        )

        require(
            np.all(masses > 0.0),
            "NEXT sadrzi nepozitivnu masu."
        )

        probabilities = (
            masses / masses.sum()
        )

        require(
            abs(
                float(probabilities.sum())
                - 1.0
            ) < TOL,
            "Izlazne grane nisu normalizovane."
        )

        require(
            np.all(probabilities > 0.0),
            "Nulta verovatnoca prelaza."
        )

        costs = -np.log(
            probabilities
        )

        require(
            np.all(costs >= -TOL),
            "Dijkstra ne prihvata negativne troskove."
        )

        costs = np.maximum(
            costs,
            0.0
        )

        result = EdgeDistribution(
            candidates=candidates,
            probabilities=probabilities,
            costs=costs,
            signal=signal
        )

        self.cache[key] = result

        return result

    def log_probability(
        self,
        indices
    ):

        indices = tuple(
            int(x)
            for x in indices
        )

        require(
            len(indices) == self.k,
            "Neispravna duzina putanje."
        )

        require(
            tuple(sorted(indices)) == indices,
            "Putanja nije rastuca."
        )

        require(
            len(set(indices)) == self.k,
            "Putanja sadrzi duplikate."
        )

        a = self.start
        b = self.start

        result = 0.0

        for step, candidate in enumerate(
            indices
        ):

            edge = self.edges(
                step,
                a,
                b
            )

            position = (
                candidate
                - int(edge.candidates[0])
            )

            require(
                0 <= position < len(edge.candidates),
                "Kandidat nije dostupan u grafu."
            )

            require(
                int(edge.candidates[position])
                == candidate,
                "Neispravna putanja kroz graf."
            )

            result += math.log(
                float(
                    edge.probabilities[position]
                )
            )

            a, b = (
                b,
                candidate
            )

        return result


# ======================================================================
# EXACT GLOBAL NORMALIZATION
# ======================================================================
#
# Stanje grafa:
#
# (a,b)
#
# a = pretposlednji broj
# b = poslednji broj
#
# Buduca tranzicija zavisi samo od ovog
# stanja, nivoa i naucene kvantne memorije.
#
# Dinamicko sabiranje svih putanja daje:
#
# - tacnu ukupnu masu raspodele
# - tacan broj kombinacija
# - marginalne verovatnoce svih brojeva
# - drugi moment raspodele
#
# ======================================================================

@dataclass
class DistributionStatistics:

    total_probability: float

    combination_count: int

    second_moment: float

    marginals: np.ndarray


def exact_distribution_statistics(graph):

    n = graph.n
    k = graph.k

    start = graph.start

    current_mass = {
        (start, start): 1.0
    }

    current_count = {
        (start, start): 1
    }

    current_second = {
        (start, start): 1.0
    }

    marginals = np.zeros(
        n,
        dtype=np.float64
    )

    for step in range(k):

        next_mass = {}
        next_count = {}
        next_second = {}

        for state, mass in current_mass.items():

            a, b = state

            paths = current_count[state]

            second = current_second[state]

            edge = graph.edges(
                step,
                a,
                b
            )

            for candidate, probability in zip(
                edge.candidates,
                edge.probabilities
            ):

                candidate = int(
                    candidate
                )

                probability = float(
                    probability
                )

                new_state = (
                    b,
                    candidate
                )

                incoming = (
                    mass * probability
                )

                next_mass[new_state] = (
                    next_mass.get(
                        new_state,
                        0.0
                    )
                    + incoming
                )

                next_count[new_state] = (
                    next_count.get(
                        new_state,
                        0
                    )
                    + paths
                )

                next_second[new_state] = (
                    next_second.get(
                        new_state,
                        0.0
                    )
                    + second
                    * probability ** 2
                )

                marginals[candidate] += (
                    incoming
                )

        current_mass = next_mass
        current_count = next_count
        current_second = next_second

        level_mass = math.fsum(
            current_mass.values()
        )

        require(
            abs(level_mass - 1.0) < 1.0e-9,
            "Masa nivoa grafa nije jedan."
        )

    total_probability = math.fsum(
        current_mass.values()
    )

    combination_count = sum(
        current_count.values()
    )

    second_moment = math.fsum(
        current_second.values()
    )

    expected = math.comb(
        n,
        k
    )

    require(
        combination_count == expected,
        "Graf ne obuhvata sve kombinacije."
    )

    require(
        abs(
            total_probability - 1.0
        ) < 1.0e-9,
        "Zajednicka raspodela nije normalizovana."
    )

    require(
        abs(
            float(marginals.sum())
            - k
        ) < 1.0e-8,
        "Zbir marginalnih verovatnoca nije sedam."
    )

    require(
        np.all(marginals >= -TOL),
        "Negativna marginalna verovatnoca."
    )

    require(
        np.all(marginals <= 1.0 + TOL),
        "Marginalna verovatnoca veca od jedan."
    )

    require(
        second_moment > 0.0
        and second_moment <= 1.0 + TOL,
        "Neispravan drugi moment raspodele."
    )

    return DistributionStatistics(
        total_probability=total_probability,
        combination_count=combination_count,
        second_moment=second_moment,
        marginals=marginals
    )


# ======================================================================
# DIJKSTRA EXACT GLOBAL MAP
# ======================================================================
#
# Trosak prelaza:
#
# cost = -log P(c|a,b,H)
#
# Trosak cele putanje:
#
# sum cost = -log P(S|H)
#
# Najkraca putanja je najverovatnija sedmorka.
#
# Prosireno stanje:
#
# (step, a, b, run)
#
# run cuva duzinu trenutnog uzastopnog niza.
#
# Sve kasnije odluke zavise samo od ovog stanja.
#
# ======================================================================

@dataclass
class RouteResult:

    indices: tuple

    cost: float

    probability: float

    expanded: int

    relaxed: int


def dijkstra_map(
    graph,
    max_run
):

    start = graph.start

    initial_state = (
        0,
        start,
        start,
        0
    )

    queue = [
        (
            0.0,
            (),
            initial_state
        )
    ]

    best = {
        initial_state: (
            0.0,
            ()
        )
    }

    expanded = 0
    relaxed = 0

    while queue:

        cost, path, state = (
            heapq.heappop(queue)
        )

        stored = best.get(
            state
        )

        if stored is None:
            continue

        if stored != (
            cost,
            path
        ):
            continue

        step, a, b, run = state

        expanded += 1

        if step == graph.k:

            direct_log_probability = (
                graph.log_probability(path)
            )

            require(
                abs(
                    direct_log_probability
                    + cost
                ) < 1.0e-9,
                "Dijkstra trosak nije dosledan verovatnoci."
            )

            require(
                longest_run(path) <= max_run,
                "Nedozvoljen niz u Dijkstra putanji."
            )

            probability = check_probability(
                math.exp(
                    direct_log_probability
                )
            )

            return RouteResult(
                indices=path,
                cost=cost,
                probability=probability,
                expanded=expanded,
                relaxed=relaxed
            )

        edge = graph.edges(
            step,
            a,
            b
        )

        for candidate, edge_cost in zip(
            edge.candidates,
            edge.costs
        ):

            candidate = int(
                candidate
            )

            edge_cost = float(
                edge_cost
            )

            if (
                step > 0
                and candidate == b + 1
            ):

                next_run = (
                    run + 1
                )

            else:

                next_run = 1

            if next_run > max_run:
                continue

            next_state = (
                step + 1,
                b,
                candidate,
                next_run
            )

            next_path = (
                path + (candidate,)
            )

            next_cost = (
                cost + edge_cost
            )

            existing = best.get(
                next_state
            )

            candidate_record = (
                next_cost,
                next_path
            )

            if (
                existing is None
                or candidate_record < existing
            ):

                best[next_state] = (
                    candidate_record
                )

                heapq.heappush(
                    queue,
                    (
                        next_cost,
                        next_path,
                        next_state
                    )
                )

                relaxed += 1

    raise RuntimeError(
        "Dijkstra nije pronasao dozvoljenu putanju."
    )


# ======================================================================
# NEZAVISNA PROVERA GLOBALNOG MAKSIMUMA
# ======================================================================
#
# Obrnuta Bellmanova rekurzija na istom grafu.
#
# Ova provera ne koristi Dijkstra prioritetni red.
#
# ======================================================================

def verify_global_map(
    graph,
    result,
    max_run
):

    @lru_cache(maxsize=None)
    def suffix(
        step,
        a,
        b,
        run
    ):

        if step == graph.k:
            return 0.0

        edge = graph.edges(
            step,
            a,
            b
        )

        best = math.inf

        for candidate, probability in zip(
            edge.candidates,
            edge.probabilities
        ):

            candidate = int(
                candidate
            )

            if (
                step > 0
                and candidate == b + 1
            ):

                following_run = (
                    run + 1
                )

            else:

                following_run = 1

            if following_run > max_run:
                continue

            tail = suffix(
                step + 1,
                b,
                candidate,
                following_run
            )

            if not math.isfinite(tail):
                continue

            cost = (
                -math.log(
                    float(probability)
                )
                + tail
            )

            if cost < best:
                best = cost

        return best

    optimum = suffix(
        0,
        graph.start,
        graph.start,
        0
    )

    require(
        math.isfinite(optimum),
        "Bellmanova provera nije nasla maksimum."
    )

    require(
        abs(
            optimum - result.cost
        ) < 1.0e-9,
        "Dijkstra i Bellman se ne slazu."
    )

    suffix.cache_clear()


# ======================================================================
# PROVERA KVANTNE INTERFERENCIJE
# ======================================================================

def check_quantum_interference():

    parameters = PARAMETERS[3]

    kernel = build_quantum_kernel(
        parameters.angle,
        parameters.phase
    )

    table = np.asarray(
        kernel.table,
        dtype=np.float64
    ).reshape(
        2,
        2,
        2
    )

    test_states = (
        (0.00, 0.00, 0.00),
        (1.00, 1.00, 1.00),
        (0.21, 0.73, 0.32),
        (0.85, 0.12, 0.47),
        (0.34, 0.51, 0.93),
    )

    for direct, first, second in test_states:

        expected = 0.0

        for d, a, b in product(
            (0, 1),
            repeat=3
        ):

            weight = (
                (
                    direct
                    if d
                    else 1.0 - direct
                )
                *
                (
                    first
                    if a
                    else 1.0 - first
                )
                *
                (
                    second
                    if b
                    else 1.0 - second
                )
            )

            expected += (
                weight * table[d, a, b]
            )

        actual = mixed_quantum_signal(
            direct,
            first,
            second,
            kernel,
            initial=False
        )

        require(
            abs(
                actual - expected
            ) < 1.0e-10,
            "Kvantna mesavina nije dosledna Qiskit tabeli."
        )

    for p in (
        0.0,
        0.23,
        0.71,
        1.0
    ):

        rho = memory_density(p)

        require(
            abs(
                np.trace(rho) - 1.0
            ) < TOL,
            "Trag memorije nije jedan."
        )

        require(
            float(
                np.linalg.eigvalsh(
                    rho
                ).min()
            ) >= -TOL,
            "Memorija nije pozitivno semidefinitna."
        )

    direct_change = abs(
        mixed_quantum_signal(
            0.90,
            0.30,
            0.20,
            kernel
        )
        -
        mixed_quantum_signal(
            0.10,
            0.30,
            0.20,
            kernel
        )
    )

    indirect_change = abs(
        mixed_quantum_signal(
            0.40,
            0.80,
            0.90,
            kernel
        )
        -
        mixed_quantum_signal(
            0.40,
            0.10,
            0.20,
            kernel
        )
    )

    require(
        direct_change > 1.0e-8,
        "Direktna putanja ne utice na predikciju."
    )

    require(
        indirect_change > 1.0e-8,
        "Posredna putanja ne utice na predikciju."
    )


# ======================================================================
# MALI PROBLEM ZA PROVERU NORMALIZACIJE I MAP
# ======================================================================

def internal_draws():

    return np.asarray(
        [
            [0, 1, 2, 3, 5, 7, 9],
            [1, 2, 3, 4, 6, 8, 10],
            [0, 2, 4, 5, 6, 7, 10],
            [1, 3, 4, 5, 7, 8, 9],
            [0, 1, 2, 6, 7, 9, 10],
            [0, 2, 3, 4, 5, 8, 10],
            [1, 2, 4, 6, 7, 8, 9],
            [0, 1, 3, 5, 6, 9, 10],
            [0, 2, 3, 6, 7, 8, 10],
            [1, 2, 4, 5, 6, 8, 9],
            [0, 1, 3, 4, 7, 9, 10],
            [0, 2, 4, 5, 7, 8, 9],
        ],
        dtype=np.int16
    )


def check_small_graph():

    n = 11
    k = 7

    draws = internal_draws()

    memory = QuantumEdgeMemory(
        n
    )

    for draw in draws:

        memory.update(
            draw
        )

    parameters = PARAMETERS[5]

    graph = QuantumRouteGraph(
        memory,
        parameters,
        k
    )

    statistics = (
        exact_distribution_statistics(
            graph
        )
    )

    route = dijkstra_map(
        graph,
        MAX_RUN
    )

    verify_global_map(
        graph,
        route,
        MAX_RUN
    )

    brute_mass = 0.0
    brute_second = 0.0

    brute_best = -math.inf

    brute_marginals = np.zeros(
        n,
        dtype=np.float64
    )

    brute_count = 0

    for indices in combinations(
        range(n),
        k
    ):

        log_probability = (
            graph.log_probability(
                indices
            )
        )

        probability = math.exp(
            log_probability
        )

        brute_mass += probability

        brute_second += (
            probability ** 2
        )

        brute_count += 1

        brute_marginals[
            np.asarray(
                indices,
                dtype=np.int64
            )
        ] += probability

        if longest_run(indices) <= MAX_RUN:

            brute_best = max(
                brute_best,
                log_probability
            )

    require(
        brute_count
        == statistics.combination_count,
        "Mali graf nema tacan broj putanja."
    )

    require(
        abs(
            brute_mass - 1.0
        ) < 1.0e-9,
        "Mala eksplicitna normalizacija nije prosla."
    )

    require(
        abs(
            brute_second
            - statistics.second_moment
        ) < 1.0e-10,
        "Drugi moment nije dosledan."
    )

    require(
        np.allclose(
            brute_marginals,
            statistics.marginals,
            atol=1.0e-9,
            rtol=0.0
        ),
        "Marginalne verovatnoce nisu dosledne."
    )

    require(
        abs(
            brute_best + route.cost
        ) < 1.0e-9,
        "Dijkstra nije pronasao pravi globalni maksimum."
    )


# ======================================================================
# PROVERA HRONOLOGIJE
# ======================================================================

def check_chronology():

    draws = internal_draws()

    n = 11
    k = 7

    parameters = PARAMETERS[4]

    start = 5
    stop = len(draws)

    transitions, memory = prepare_transitions(
        draws=draws,
        n=n,
        k=k,
        start=start,
        stop=stop
    )

    vectorized_nll = evaluate_transitions(
        transitions,
        parameters
    )

    alternative = QuantumEdgeMemory(
        n
    )

    losses = []

    for t, draw in enumerate(draws):

        if t >= start:

            graph = QuantumRouteGraph(
                alternative,
                parameters,
                k
            )

            log_probability = (
                graph.log_probability(
                    draw
                )
            )

            losses.append(
                -log_probability
            )

        alternative.update(
            draw
        )

    independent_nll = float(
        np.mean(losses)
    )

    require(
        abs(
            independent_nll
            - vectorized_nll
        ) < 1.0e-9,
        "Hronoloska evaluacija nije dosledna."
    )

    require(
        np.array_equal(
            memory.hits,
            alternative.hits
        ),
        "Memorije istorijskih pogodaka se razlikuju."
    )

    require(
        np.array_equal(
            memory.exposure,
            alternative.exposure
        ),
        "Memorije istorijskih prelaza se razlikuju."
    )

    require(
        memory.count == len(draws),
        "Nepotpuna zavrsna memorija."
    )


# ======================================================================
# PROVERA GRADJE GRAFA
# ======================================================================

def check_graph_boundaries():

    candidates, counts = graph_geometry(
        N,
        K,
        0,
        N
    )

    require(
        int(candidates[0]) == 0,
        "Prvi nivo ne pocinje od broja 1."
    )

    require(
        int(candidates[-1]) == N - K,
        "Pogresna gornja granica prvog nivoa."
    )

    require(
        int(counts.sum()) == TOTAL,
        "Prvi nivo ne obuhvata sve sedmorke."
    )

    candidates, counts = graph_geometry(
        N,
        K,
        K - 1,
        N - 2
    )

    require(
        len(candidates) == 1,
        "Pogresna poslednja grana."
    )

    require(
        int(candidates[0]) == N - 1,
        "Pogresan poslednji broj."
    )

    require(
        float(counts[0]) == 1.0,
        "Poslednja grana mora imati jedan nastavak."
    )


# ======================================================================
# GLAVNE INTERNE PROVERE
# ======================================================================

def run_internal_checks():

    require(
        TOTAL == 15380937,
        "Pogresan broj Loto 7/39 kombinacija."
    )

    require(
        len(FILES) == 3,
        "Potrebna su tri CSV fajla."
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje nisu jedinstvene."
    )

    require(
        len(PARAMETERS) > 0,
        "Nema parametara za validaciju."
    )

    for parameters in PARAMETERS:

        require(
            0.0 < parameters.strength < 1.0,
            "Neispravna jacina kvantne interferencije."
        )

        require(
            parameters.memory_scale > 0.0,
            "Neispravna skala kvantne memorije."
        )

        require(
            math.isfinite(parameters.angle)
            and math.isfinite(parameters.phase),
            "Neispravan kvantni ugao."
        )

        build_quantum_kernel(
            parameters.angle,
            parameters.phase
        )

    check_graph_boundaries()

    check_quantum_interference()

    check_small_graph()

    check_chronology()


# ======================================================================
# REZULTAT PO CSV FAJLU
# ======================================================================

@dataclass
class PredictionResult:

    path: Path

    validation_nll: float
    test_nll: float

    numbers: tuple

    probability: float
    cost: float

    parameters: Parameters

    marginals: np.ndarray

    edge_memory: np.ndarray

    second_moment: float

    combination_count: int

    expanded: int
    relaxed: int

    history_size: int


# ======================================================================
# OBRADA JEDNOG CSV FAJLA
# ======================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    count = len(draws)

    train_end = int(
        count * TRAIN_RATIO
    )

    valid_end = int(
        count
        * (TRAIN_RATIO + VALID_RATIO)
    )

    require(
        2 <= train_end < valid_end < count,
        "Neispravne hronoloske granice."
    )

    # --------------------------------------------------------------
    # 1. TRENING I VALIDACIJA
    # --------------------------------------------------------------

    validation, validation_memory = (
        prepare_transitions(
            draws=draws,
            n=N,
            k=K,
            start=train_end,
            stop=valid_end
        )
    )

    parameters, validation_nll = (
        choose_parameters(
            validation
        )
    )

    require(
        validation_memory.count == valid_end,
        "Validaciona memorija nije potpuna."
    )

    del validation
    del validation_memory

    # --------------------------------------------------------------
    # 2. NEZAVISNI HRONOLOSKI TEST
    # --------------------------------------------------------------
    #
    # Parametri su zakljucani pre testa.
    #
    # Svako test kolo ocenjuje se pre njegovog
    # ulaska u memoriju grana.
    # --------------------------------------------------------------

    test, final_memory = prepare_transitions(
        draws=draws,
        n=N,
        k=K,
        start=valid_end,
        stop=count
    )

    test_nll = evaluate_transitions(
        test,
        parameters
    )

    del test

    require(
        final_memory.count == count,
        "Zavrsna memorija ne sadrzi celu istoriju."
    )

    # --------------------------------------------------------------
    # 3. NEXT KVANTNI GRAF
    # --------------------------------------------------------------

    graph = QuantumRouteGraph(
        memory=final_memory,
        parameters=parameters,
        k=K
    )

    # --------------------------------------------------------------
    # 4. TACNA NORMALIZACIJA
    # --------------------------------------------------------------

    statistics = exact_distribution_statistics(
        graph
    )

    require(
        statistics.combination_count == TOTAL,
        "Nisu obuhvacene sve Loto kombinacije."
    )

    # --------------------------------------------------------------
    # 5. DIJKSTRA GLOBALNI MAKSIMUM
    # --------------------------------------------------------------

    route = dijkstra_map(
        graph,
        MAX_RUN
    )

    # --------------------------------------------------------------
    # 6. NEZAVISNA BELLMANOVA PROVERA
    # --------------------------------------------------------------

    verify_global_map(
        graph,
        route,
        MAX_RUN
    )

    # --------------------------------------------------------------
    # 7. PROVERA OPSTIH USLOVA
    # --------------------------------------------------------------

    numbers = tuple(
        int(x) + 1
        for x in route.indices
    )

    require(
        len(numbers) == K,
        "NEXT nema sedam brojeva."
    )

    require(
        len(set(numbers)) == K,
        "NEXT sadrzi duplikate."
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N,
        "NEXT je izvan intervala 1-39."
    )

    require(
        longest_run(numbers) <= MAX_RUN,
        "NEXT sadrzi vise od cetiri uzastopna broja."
    )

    # Direktna ponovna provera verovatnoce.

    verified_probability = math.exp(
        graph.log_probability(
            route.indices
        )
    )

    require(
        math.isclose(
            verified_probability,
            route.probability,
            rel_tol=1.0e-10,
            abs_tol=1.0e-15
        ),
        "NEXT verovatnoca nije dosledna."
    )

    return PredictionResult(
        path=path,
        validation_nll=validation_nll,
        test_nll=test_nll,
        numbers=numbers,
        probability=route.probability,
        cost=route.cost,
        parameters=parameters,
        marginals=statistics.marginals.copy(),
        edge_memory=graph.edge_memory.copy(),
        second_moment=statistics.second_moment,
        combination_count=statistics.combination_count,
        expanded=route.expanded,
        relaxed=route.relaxed,
        history_size=count
    )


# ======================================================================
# PROVERA ISTIH NEXT REZULTATA
# ======================================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.numbers != second.numbers:
            continue

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.path.name)
        print(second.path.name)

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    - second.marginals
                )
            )
        )

        memory_difference = float(
            np.max(
                np.abs(
                    first.edge_memory
                    - second.edge_memory
                )
            )
        )

        probability_difference = abs(
            first.probability
            - second.probability
        )

        moment_difference = abs(
            first.second_moment
            - second.second_moment
        )

        if (
            marginal_difference > 1.0e-10
            or probability_difference > 1.0e-15
            or moment_difference > 1.0e-15
        ):

            print(
                "Razlicite kvantne raspodele imaju isti MAP."
            )

        elif (
            memory_difference < 1.0e-11
            and first.parameters == second.parameters
        ):

            print(
                "Kvantne memorije i parametri su numericki isti."
            )

            print(
                "Potrebna je provera degeneracije."
            )

        else:

            print(
                "Razlicite memorije daju isti NEXT."
            )

            print(
                "Provere nisu utvrdile razliku raspodela."
            )

        if DETAILS:

            print(
                f"Razlika margina  | {marginal_difference:.12e}"
            )

            print(
                f"Razlika memorija | {memory_difference:.12e}"
            )

            print(
                f"Razlika MAP P    | {probability_difference:.12e}"
            )

            print(
                f"Razlika momenta  | {moment_difference:.12e}"
            )


# ======================================================================
# ISPIS
# ======================================================================

def print_header():

    print(LINE)
    print("Quantum Shortest Path V1")
    print("Qiskit 4 Qubits | Direct and Indirect Interference")
    print("Second-Order Quantum Edge Memory")
    print("Dijkstra Exact Global MAP | Bellman Verification")
    print(LINE)


def print_result(result):

    print()

    print(result.path.name)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.numbers)}"
    )

    if DETAILS:

        print(
            f"ISTORIJA   | {result.history_size}"
        )

        print(
            f"MAP P      | {result.probability:.12e}"
        )

        print(
            f"PATH COST  | {result.cost:.12f}"
        )

        print(
            f"KOMBINACIJE| {result.combination_count}"
        )

        print(
            f"EXPANDED   | {result.expanded}"
        )

        print(
            f"RELAXED    | {result.relaxed}"
        )

        print(
            f"MOMENT 2   | {result.second_moment:.12e}"
        )

        print(
            f"PARAMETRI  | {result.parameters}"
        )


# ======================================================================
# MAIN
# ======================================================================

def main():

    print_header()

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        print_result(
            result
        )

        results.append(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla."
    )

    check_duplicate_predictions(
        results
    )

    print()
    print(LINE)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Shortest Path V1
Qiskit 4 Qubits | Direct and Indirect Interference
Second-Order Quantum Edge Memory
Dijkstra Exact Global MAP | Bellman Verification
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54828304
TEST       | NLL 16.54839046
NEXT       | 02 03 04 07 14 18 39

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54840827
TEST       | NLL 16.54906561
NEXT       | 02 10 14 18 25 27 29

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54801689
TEST       | NLL 16.55046009
NEXT       | 01 04 17 19 21 36 38

==================================================================
"""



"""
Dinamičko određivanje najkraće putanje kroz graf sa promenljivim troškovima prelaza.

Za NEXT:
- Usmereni graf sa sedam nivoa izbora.
- Kvantnu memoriju prelaza između brojeva.
- Qiskit interferenciju direktnih i posrednih putanja.
- Trošak prelaza koji zavisi i od prethodnog koraka.
- Dijkstrin algoritam sa negativnim logaritmom verovatnoće kao troškom.
- Exact Global MAP.
Razlika u odnosu na raniji TSP je što ovde tražim optimalnu otvorenu putanju kroz sedam nivoa, bez povratka na početak.

Proveravam pravila i kako da Dijkstrina pretraga pronađe najverovatniju sedmorku kada cena prelaza zavisi od dva prethodna broja.


Svaka sedmorka ima jednu rastuću putanju. 
Pri izboru sledećeg broja Qiskit poredi direktnu vezu sa putem preko poslednjeg izabranog broja. 
U cenu prelaza ulazi i broj mogućih nastavaka, da kratka grana ne bi dobila prednost samo zato što ima manje izbora.


- Usmereni graf sa sedam nivoa.
- Qiskit 4 kubita i kvantna memorija prelaza.
- Interferencija direktnih i posrednih putanja.
- Troškovi prelaza zavisni od prethodna dva broja.
- Dijkstrin algoritam za Exact Global MAP.
- Tačna normalizacija svih 15.380.937 kombinacija.

Kvantno prediktivno jezgro koristi Qiskit amplitude. 
Dijkstrin algoritam obavlja klasično dekodiranje. 
Nema klasičnog ML regresora.


Verovatnoća svakog narednog broja menja se u zavisnosti od već izabrane putanje i interferencije kvantnih memorija grana.

Ugrađene su provere:
- Qiskit amplituda direktnih i posrednih putanja.
- Hronologije učenja.
- Normalizacije kompletne raspodele.
- Dijkstrinog maksimuma nezavisnom Bellmanovom rekurzijom.
- Potpune pretrage na manjem kontrolnom problemu.

Učenje koeficijenata mešavine kvantnih stanja koristi klasičnu statistiku prethodnih prelaza. 
Qiskit određuje interferenciju koja ulazi direktno u predikciju. 
"""
