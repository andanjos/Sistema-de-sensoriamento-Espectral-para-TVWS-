"""Sensoriamento de quatro canais de TV para o GNU Radio Companion.

O processamento NumPy também pode ser usado sem GNU Radio em ensaios offline.
"""
import numpy as np

try:
    from gnuradio import gr
    import pmt
except ModuleNotFoundError as exc:
    if exc.name not in ("gnuradio", "pmt"):
        raise
    gr = None

FRAME = 139264
THRESHOLDS = dict(EDSF=0.25, ED=0.25, GLRT=1.4983, HRT=1.1912,
                  MEHM=1.9686, MMED=2.9372, MSEE=1.1558)
NETWORKS = ("SimpleNet", "DenseNet", "CNN")


def channels(iq, neural=False):
    """Retorna [canal, ramo, amostra] na ordem −9, −3, +3 e +9 MHz."""
    x = np.asarray(iq)
    if x.ndim != 2 or x.shape[0] != 2 or x.shape[1] < FRAME:
        raise ValueError("Forneça dois ramos com pelo menos 139264 amostras cada.")
    # Na rota neural, 138240 é múltiplo de 5 e de 256. Os centros e a
    # decimação por cinco são exatos na grade da FFT de 30,72 MS/s.
    length, width = (138240, 27648) if neural else (FRAME, 9210)
    spectrum = np.fft.fft(x[:, :length].astype(np.complex128), axis=-1)
    centers = np.rint(np.array([-9, -3, 3, 9]) * length / 30.72).astype(int)
    offsets = np.arange(-width // 2, width // 2)
    bins = (centers[:, None] + offsets) % length
    bands = np.fft.ifftshift(spectrum[:, bins], axes=-1)
    result = np.fft.ifft(bands, axis=-1).transpose(1, 0, 2)
    # A rede espera a escala de amplitude do receptor a 6,144 MS/s.
    # A rota clássica mantém a escala dos limiares do transceptor.
    return result * (width / length) if neural else result


def classical(x, method):
    """Uma estatística por canal. Cada matriz Y contém dois ramos."""
    if method in ("ED", "EDSF"):
        power = np.sum(np.abs(x)**2, axis=-1)
        # O máximo implementa o OU das decisões individuais.
        return power.max(axis=1) if method == "ED" else power.sum(axis=1)
    r = x @ x.conj().transpose(0, 2, 1) / x.shape[-1]
    lo, hi = np.linalg.eigvalsh(r).T
    with np.errstate(divide="ignore", invalid="ignore"):
        if method == "HRT":
            score = r[:, 0, 0].real * r[:, 1, 1].real / (lo * hi)
        elif method == "GLRT":
            score = 2 * hi / (lo + hi)
        elif method == "MEHM":
            score = hi * (1 / lo + 1 / hi) / 2
        elif method == "MMED":
            score = hi / lo
        elif method == "MSEE":
            score = (hi + lo) / (2 * np.sqrt(hi * lo))
        else:
            raise ValueError("Detector desconhecido")
    # Uma matriz nula não tem energia. Para um único autovalor positivo,
    # as razões com denominador nulo são tratadas como ocupação conservadora.
    if method != "GLRT":
        score = np.where(lo <= 0, np.inf, score)
    return np.where(hi <= 0, 0.0, score)


def predict(z, model, name):
    """Calcula P(H1) a partir de janelas já padronizadas, uma por linha."""
    if name not in NETWORKS:
        raise ValueError("Rede desconhecida")
    if name == "CNN":
        # Eixos do lote: exemplo, posição espectral, mapa de atributos.
        z = z[:, :, None]
        for i in ("1", "2"):
            w = model["conv" + i]  # comprimento, mapas de entrada e de saída
            pad = w.shape[0] // 2
            padded = np.pad(z, ((0, 0), (pad, pad), (0, 0)))
            win = np.lib.stride_tricks.sliding_window_view(padded, len(w), axis=1)
            z = np.einsum("btck,kco->bto", win, w) + model["bias" + i]
            # Normalização em inferência com os momentos salvos no treino.
            z = np.maximum(0, z * model["scale" + i] + model["offset" + i])
            even = 2 * (z.shape[1] // 2)
            z = np.maximum(z[:, :even:2], z[:, 1:even:2])
        # MATLAB percorre primeiro a posição espectral de cada mapa.
        z = z.transpose(0, 2, 1).reshape(len(z), -1)
    depth = 4 if name == "DenseNet" else 2
    for i in range(1, depth + 1):
        z = z @ model["W" + str(i)].T + model["b" + str(i)]
        if i < depth:
            z = np.maximum(0, z)
    exp = np.exp(z - z.max(axis=1, keepdims=True))
    return exp[:, 1] / exp.sum(axis=1)


def load_model(path, name):
    """Somente arquivos numéricos gerados por exportar_tvws.m."""
    from scipy.io import loadmat
    if not path:
        raise ValueError("Informe ModelFile para a rede selecionada.")
    data = loadmat(path)
    if str(data["network"].item()) != name:
        raise ValueError("O modelo não corresponde a Statistic.")
    model = {k: np.asarray(v, dtype=np.float32) for k, v in data.items()
             if not k.startswith("__") and k != "network"}
    n = model["mu"].size
    if not all(np.isfinite(v).all() for v in model.values()):
        raise ValueError("Parâmetro não finito no modelo.")
    if not 4 <= n <= 27648 or model["mu"].shape != (1, n) or (
            model["sigma"].shape != (1, n) or np.any(model["sigma"] <= 0)):
        raise ValueError("Normalização inválida.")
    # Teste antes de publicar qualquer decisão, inclusive da ordem de H0/H1.
    if model["probe"].shape != (8, n) or model["reference"].shape != (8, 1):
        raise ValueError("Referência incompatível.")
    actual = predict(model["probe"], model, name)
    if not np.allclose(actual, model["reference"][:, 0], atol=2e-4, rtol=1e-4):
        raise ValueError("A inferência diverge da referência exportada pelo MATLAB.")
    return model


def neural_scores(bands, model, name, branch):
    # Uma janela central por canal, evitando as bordas da FFT do quadro.
    n = model["mu"].size
    start = (bands.shape[-1] - n) // 2
    x = bands[:, branch, start:start+n]
    features = np.log10(np.abs(np.fft.fft(x, axis=1)) + 1e-6).astype(np.float32)
    return predict((features - model["mu"]) / model["sigma"], model, name)


class blk(gr.sync_block if gr is not None else object):
    """Bloco síncrono com duas entradas complexas e saída de mensagens ss."""

    def __init__(self, Statistic="EDSF", ModelFile="", Branch=0, Threshold=-1.0):
        if gr is None:
            raise ImportError("O bloco requer GNU Radio e PMT.")
        if Statistic not in (*THRESHOLDS, *NETWORKS) or Branch not in (0, 1):
            raise ValueError("Confira Statistic e Branch.")
        gr.sync_block.__init__(self, name="TVWS", in_sig=[np.complex64]*2, out_sig=[])
        self.method = Statistic
        self.branch = int(Branch)
        self.model = load_model(ModelFile, Statistic) if Statistic in NETWORKS else None
        self.threshold = THRESHOLDS.get(Statistic, 0.5) if Threshold == -1 else Threshold
        if not np.isfinite(self.threshold) or self.threshold < 0 or (
                self.model is not None and self.threshold > 1):
            raise ValueError("Limiar inválido.")
        self.history = [15] * 9
        self.last, self.first, self.second = 16, 15, 16
        self.message_port_register_out(pmt.intern("ss"))
        self.set_output_multiple(FRAME)

    def work(self, input_items, output_items):
        x = channels(input_items, self.model is not None)
        if self.model is None:
            scores = classical(x, self.method)
        else:
            scores = neural_scores(x, self.model, self.method, self.branch)
        # Cada bit igual a 1 representa um canal livre. Não libere um canal
        # cuja estatística seja indefinida.
        free = np.isfinite(scores) & (scores <= self.threshold)
        mask = sum(1 << j for j in range(4) if free[j])
        self.history = self.history[1:] + [mask]
        mode = int(np.argmax(np.bincount(self.history)))
        # Mesma votação por máscara e confirmação temporal do transceptor.
        if self.first != mode:
            self.first = mode
        elif self.second != mode:
            self.second = mode
        elif self.last != mode:
            self.last = mode
            payload = pmt.make_u8vector(1, mode)
            self.message_port_pub(pmt.intern("ss"), pmt.cons(pmt.PMT_NIL, payload))
        return FRAME
