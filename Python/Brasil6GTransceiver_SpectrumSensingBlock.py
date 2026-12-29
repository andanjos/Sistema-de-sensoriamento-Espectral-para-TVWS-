"""
Embedded Python Blocks:

Each time this file is saved, GRC will instantiate the first class it finds
to get ports and parameters of your block. The arguments to __init__  will
be the parameters. All of them are required to have default values!
"""

import time
from gnuradio import gr

import pmt
import numpy as np
from numpy.fft import fft, ifft, fftshift, ifftshift
# import matplotlib.pyplot as plt

from numpy import linalg as LA
import pandas as pd

# Taxa nominal usada no recorte espectral antes da IFFT (aprox. 2,032 MS/s).
master_clock = (128.0 / 63.0) * 1e6


class blk(gr.sync_block):  # other base classes are basic_block, decim_block, interp_block
    """Sensoriamento de quatro canais de TV no transceptor Brasil 6G."""

    def __init__(self, Statistic='EDSF'):  # only default arguments here
        """arguments to this function show up as parameters in GRC"""
        gr.sync_block.__init__(
            self,
            name='Spectrum Sensing',   # will show up in GRC
            # Dois fluxos I/Q simultâneos. A saída é uma mensagem na porta ss.
            in_sig=[np.complex64, np.complex64],
            out_sig=[]
        )
        # Os limiares são fixos e dependem da configuração do ensaio. A escolha
        # ocorre na criação do bloco. Alterar apenas Statistic depois disso
        # não recalcula o limiar.
        self.Statistic = Statistic
        if Statistic == 'EDSF':
            self.threshold = 0.25
        elif Statistic == 'ED':
            self.threshold = 0.25
        elif Statistic == 'GLRT':
            self.threshold = 1.4983
        elif Statistic == 'HRT':
            self.threshold = 1.1912
        elif Statistic == 'MEHM':
            self.threshold = 1.9686
        elif Statistic == 'MMED':
            self.threshold = 2.9372
        elif Statistic == 'MSEE':
            self.threshold = 1.1558
        TBW = 24e6  # Total bandwidth (TBW) under sensing (24 MHz)
        # Number of samples per TBW MHz bandwidth (BW)
        self.nSamplesTBW = int(139264)
        # BW of each TV channel in the TBW (6 MHz for ISDB-T or 8 MHz for DVB-T signals)
        self.BW = 6e6
        # Number of sensing channels (nSChannels) -> (4 for ISDB-T or 3 for DVB-T signals)
        self.nTVCHs = int(TBW/self.BW)
        # Number of samples per sensing channels
        # (int(139264/4) = 34816 samples for ISDB-T and int(139264/3) = 46421 for DVB-T signals)
        # self.nSamplesCh = int(self.nSamplesTBW/self.nTVCHs)
        # oldmask guarda a última máscara publicada. O valor 0x10 fica fora
        # das 16 combinações possíveis e força uma publicação inicial após confirmação.
        # oldmask2 e oldmask3 guardam os estados intermediários da confirmação.
        self.oldmask = 0x10
        self.oldmask2 = 0x0F
        self.oldmask3 = 0x10
        # O histórico começa com nove indicações de que todos os canais estão livres.
        self.last_values = [0x0F]*9
        self.message_port_register_out(pmt.intern("ss"))
        # O escalonador deve entregar um múltiplo do quadro. Cada chamada
        # processa e consome apenas o primeiro quadro das duas entradas.
        self.set_output_multiple(139264)
        self.countpmtmsg = 0
        self.count = 0

    def work(self, input_items, output_items):
        self.count = self.count + 1
        samples = self.do_resampling(input_items)
        # A decisão local vale 1 para ocupado. Na mensagem, o bit j vale 1
        # para livre. Partindo de 1111, retire o peso 2**j de cada canal ocupado.
        mask = 0x0F
        Decisions = self.do_sensing(
            samples, self.threshold, self.Statistic, len(input_items))
        mask = mask-np.sum(2**np.ravel(np.asarray(Decisions == 1).nonzero()))
        self.last_values.append(mask)
        self.last_values.pop(0)
        # A moda é calculada entre máscaras completas, sem votação por bit.
        # Em empate, argmax retorna a máscara de menor valor numérico.
        fmask = np.argmax(np.bincount(self.last_values))
        # Cada chamada pode atualizar apenas um registro. Uma nova máscara
        # só é publicada quando coincide com os dois registros intermediários
        # e difere da última publicação. Os registros persistem entre chamadas.
        if (fmask != self.oldmask2):
            self.oldmask2 = fmask  # register the new mask
        elif (self.oldmask3 != fmask):
            self.oldmask3 = fmask
        elif (fmask != self.oldmask):  # confirm the new mask
            self.oldmask = fmask  # Original
            # PDU com metadados vazios e um vetor de um único byte sem sinal.
            pmtmask = pmt.make_u8vector(1, fmask)
            self.message_port_pub(pmt.intern(
                'ss'), pmt.cons(pmt.PMT_NIL, pmtmask))
            print("[Spectrum Sensing (" + self.Statistic +
                  ")] Update channels available : " + str(fmask))
        return 139264

    # Resample

    def do_resampling(self, x):
        '''
        This Function rsamples the signal obtained at the UE for spectrum sensing
        The following ins assumed:
        * Sample rate 30.72 MHz                                       subframe    preamble
        * Samples acquired for sensing have 139264 samples (4.533ms) (141312   -   2048)
        * The four channels may be are present in the samples
        * The signal is centered between the 4 TV Channels
        '''
        LTESampRate = 30.72e6

        # Cada linha contém as amostras de um ramo de recepção.
        x = np.array(x)
        if int(''.join(map(str, np.shape(np.shape(x))))) == 1:
            x = np.reshape(x, (1, len(x)))

        if np.size(x, 1) >= self.nSamplesTBW:
            x = x[:, 0:self.nSamplesTBW]
        else:
            print("Number of samples smaller than 139264")
            return

        # x = np.random.randn(nsamples) + 1j*np.random.randn(nsamples)

        # each freq bin (df) is is 30.72MHz/nsamples (Hz) ~220Hz
        # A resolução da FFT é de aproximadamente 220,59 Hz por bin.
        # Cada faixa de 6 MHz contém 27.200 bins antes do recorte.
        df = float(LTESampRate/np.size(x, 1))
        X = fft(x, axis=1)                    # FFT
        # each TV chan is 6MHz/df (27200 bins)
        bw = int(round(self.BW/df))

        # Each BW channel in freq domain
        CHs = np.zeros((self.nTVCHs, bw, np.size(x, 0)), dtype=np.complex_)
        count = 0
        if self.nTVCHs == 3:
            for indx in [1, 0, -1]:
                CHs[count] = np.reshape(fftshift(
                    np.roll(X, indx*bw, axis=1)[:, 0:bw], axes=(1,)), (1, bw, np.size(x, 0)))
                count = count + 1
            # print("CHs0 = \n", CHs[:, 0:3])
        else:
            # Preserve a sequência de deslocamentos do transceptor. O índice do bit
            # segue a ordem de extração. Valide a correspondência com as frequências
            # físicas usando tons conhecidos antes de interpretar a máscara.
            for indx in [2, 1, 0, 3]:
                CHs[count] = np.reshape(fftshift(
                    np.roll(X, indx*bw, axis=1)[:, 0:bw], axes=(1,)), (1, bw, np.size(x, 0)))
                count = count + 1
        # As linhas ficam agrupadas por canal, com dois ramos consecutivos.
        CHs = np.reshape(CHs, (self.nTVCHs*np.size(x, 0), bw))

        # Downsample to ~master_clock
        # Arredonde para um comprimento par e retenha as duas extremidades
        # do espectro de cada linha. Com os parâmetros atuais, são 9.210 bins.
        bw = 2*int(round(master_clock/df)/2)
        CHsAux = np.zeros(
            (self.nTVCHs*np.size(x, 0), bw), dtype=np.complex_)
        for indx in range(self.nTVCHs*np.size(x, 0)):
            CHsAux[indx] = np.concatenate(
                (CHs[indx, 0:bw//2], CHs[indx, -bw//2:]))
        CHs = CHsAux

        # Returning signal to time domain
        # A IFFT retorna uma série complexa por linha. A escala resultante
        # influencia diretamente os limiares dos detectores de energia.
        chs = ifft(CHs)
        return chs

    # Sensing Function
    def do_sensing(self, rx_signal, threshold, Statistic, nAnts):
        # Cada linha de indx aponta para os ramos do mesmo canal. Todos os
        # métodos usam comparação estrita. A igualdade com o limiar indica livre.
        if Statistic == 'EDSF':
            # EDSF soma a energia de todas as amostras e antenas antes da decisão.
            Y = rx_signal
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                T[j] = np.sum(np.abs(Y[indx[j], :])**2)  # ED
            Decision = T > threshold  # TV channel occupation decision
            return Decision
        elif Statistic == 'ED':
            # ED calcula uma energia por antena e combina as decisões por OU lógico.
            Y = rx_signal
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            Decision = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                # ED (decision per antenna and then global decision by combining each antenna decision)
                T = np.sum(np.abs(Y[indx[j], :])**2, axis=1)
                # TV channel occupation decision
                Decision[j] = np.sum(T > threshold) > 0
            return Decision
        elif Statistic == 'GLRT':
            # Os cinco métodos a seguir formam R = Y Yᴴ / N por canal, sem remover
            # a média. R tem dimensão 2 x 2 para as duas entradas deste bloco.
            # GLRT divide o maior autovalor pela média aritmética dos autovalores.
            nSamples = len(rx_signal[0])  # The number of sensing samples
            Y = np.matrix(rx_signal)
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                R = np.matmul(Y[indx[j], :], Y[indx[j], :].getH()) / \
                    nSamples  # The sample covariance matrix (SCM)
                eigenvalues, eigenvectors = LA.eig(R)
                Eigs = np.real(eigenvalues)  # The eigenvalues of the SCM
                T[j] = np.real(
                    np.max(Eigs)/np.mean(Eigs))  # GLRT
            Decision = T > threshold  # TV channel occupation decision
            return Decision
        elif Statistic == 'HRT':
            # HRT divide o produto das potências dos ramos pelo determinante de R.
            # Um determinante próximo de zero torna a razão sensível à precisão.
            nSamples = len(rx_signal[0])  # The number of sensing samples
            Y = np.matrix(rx_signal)
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                R = np.matmul(Y[indx[j], :], Y[indx[j], :].getH()) / \
                    nSamples  # The sample covariance matrix (SCM)
                T[j] = np.real(np.prod(np.diag(R))/LA.det(R))  # HRT
            Decision = T > threshold  # TV channel occupation decision
            return Decision
        elif Statistic == 'MEHM':
            # MEHM compara o maior autovalor com a média harmônica dos autovalores.
            nSamples = len(rx_signal[0])  # The number of sensing samples
            Y = np.matrix(rx_signal)
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                R = np.array(np.matmul(Y[indx[j], :], Y[indx[j], :].getH()) /
                             nSamples)  # The sample covariance matrix (SCM)
                eigenvalues, eigenvectors = LA.eig(R)
                Eigs = np.real(eigenvalues)  # The eigenvalues of the SCM
                T[j] = np.max(Eigs)/(len(Eigs)/(np.sum(1/Eigs)))  # MEHM
            Decision = T > threshold  # TV channel occupation decision
            return Decision
        elif Statistic == 'MMED':
            # MMED mede a razão entre o maior e o menor autovalor.
            nSamples = len(rx_signal[0])  # The number of sensing samples
            Y = np.matrix(rx_signal)
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                R = np.array(np.matmul(Y[indx[j], :], Y[indx[j], :].getH()) /
                             nSamples)  # The sample covariance matrix (SCM)
                eigenvalues, eigenvectors = LA.eig(R)
                Eigs = np.real(eigenvalues)  # The eigenvalues of the SCM
                T[j] = np.max(Eigs)/np.min(Eigs)  # MMED
            Decision = T > threshold  # TV channel occupation decision
            return Decision
        elif Statistic == 'MSEE':
            # MSEE divide a média aritmética dos autovalores extremos pela média
            # geométrica desses mesmos extremos. Autovalores iguais e positivos dão 1.
            nSamples = len(rx_signal[0])  # The number of sensing samples
            Y = np.matrix(rx_signal)
            indx = np.linspace(0, self.nTVCHs*nAnts-1,
                               self.nTVCHs*nAnts, dtype=int).reshape(self.nTVCHs, nAnts)
            # Prealocating for computing the test statistic per TV channel
            T = np.zeros(self.nTVCHs)
            for j in range(self.nTVCHs):
                R = np.array(np.matmul(Y[indx[j], :], Y[indx[j], :].getH()) /
                             nSamples)  # The sample covariance matrix (SCM)
                eigenvalues, eigenvectors = LA.eig(R)
                Eigs = np.real(eigenvalues)  # The eigenvalues of the SCM
                T[j] = (np.max(Eigs)+np.min(Eigs)) / \
                    (2*np.sqrt(np.max(Eigs)*np.min(Eigs)))  # MSEE
            Decision = T > threshold  # TV channel occupation decision
            return Decision
