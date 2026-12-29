"""Testes offline com pesos sintéticos e referência independente para a CNN."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat
from scipy.signal import correlate
import tvws as t


def fixture(name):
    rng = np.random.default_rng(21)
    n = 100
    z = rng.normal(size=(8, n)).astype('f')
    m = dict(network=name, probe=z, mu=np.zeros((1, n)), sigma=np.ones((1, n)))
    if name == "CNN":
        z = z[:, :, None].astype(float)
        for i, k, out in [('1', 5, 16), ('2', 3, 32)]:
            w = rng.normal(0, .1, (k, z.shape[2], out))
            m['conv'+i] = w
            bias, scale, offset = rng.normal(size=(3, out))
            m['bias'+i], m['scale'+i], m['offset'+i] = bias, scale, offset
            # Correlação direta por filtro, independente das janelas do bloco.
            padded = np.pad(z, ((0, 0), (k//2, k//2), (0, 0)))
            z = np.stack([correlate(padded, w[None, :, :, j], mode='valid',
                                    method='direct')[:, :, 0] for j in range(out)], -1)
            z = np.maximum(0, (z + bias)*scale + offset)
            z = z.reshape(8, -1, 2, out).max(2)
        z = np.stack([row.ravel(order='F') for row in z])
    hidden = {'SimpleNet': [20], 'DenseNet': [100, 50, 20], 'CNN': [50]}[name]
    for i, out in enumerate(hidden+[2], 1):
        w = rng.normal(0, .1, (out, z.shape[1]))
        b = rng.normal(0, .1, out)
        m['W'+str(i)], m['b'+str(i)] = w, b
        z = z @ w.T + b
        if out != 2:
            z = np.maximum(z, 0)
    m['reference'] = 1/(1+np.exp(z[:, :1]-z[:, 1:]))
    return m


class TestTVWS(unittest.TestCase):
    def test_channels(self):
        for j, f in enumerate([-9, -3, 3, 9]):
            tone = np.exp(2j*np.pi*f*np.arange(t.FRAME)/30.72)
            for neural in (False, True):
                bands = t.channels([tone, tone*.5], neural)
                level = np.abs(bands).mean(-1)
                expected = np.zeros((4, 2))
                expected[j] = [1, .5]
                np.testing.assert_allclose(level, expected*(1 if neural else t.FRAME/9210),
                                           atol=1e-7)

    def test_classical(self):
        # R diagonal com autovalores 1 e 4.
        x = np.tile(np.diag(np.sqrt([2., 8.])), (4, 1, 1))
        expected = dict(ED=8, EDSF=10, HRT=1, GLRT=1.6, MEHM=2.5, MMED=4, MSEE=1.25)
        for name, value in expected.items():
            np.testing.assert_allclose(t.classical(x, name), value)

    def test_networks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'model.mat'
            for name in t.NETWORKS:
                m = fixture(name)
                savemat(path, m)
                model = t.load_model(path, name)
                x = np.zeros((4, 2, 100), complex)
                x[:, 1] = np.fft.ifft(10**m['probe'][:4] - 1e-6, axis=1)
                np.testing.assert_allclose(t.neural_scores(x, model, name, 1),
                                           m['reference'][:4, 0], atol=2e-5)
                m['reference'] += 1
                savemat(path, m)
                with self.assertRaises(ValueError):
                    t.load_model(path, name)


if __name__ == '__main__':
    unittest.main()
