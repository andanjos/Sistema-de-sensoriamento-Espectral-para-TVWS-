# Sensoriamento de TV com detectores clássicos e redes neurais

Esta implementação pode ser usada em um segundo **Embedded Python Block** do GNU Radio Companion. O [bloco original](../Brasil6GTransceiver_SpectrumSensingBlock.py) continua disponível. Para começar sem pesos treinados, use o modo padrão `EDSF`.

## Configuração no GNU Radio Companion

1. No ambiente do GNU Radio com PMT e NumPy 1.20 ou superior, insira um Embedded Python Block e cole o conteúdo de [tvws.py](tvws.py) no editor. Para carregar as redes, instale também SciPy no mesmo ambiente.
2. Conecte dois fluxos complexos sincronizados a 30,72 MS/s por ramo. A banda de 24 MHz deve estar centrada na frequência de sintonia. Use buffers capazes de acomodar 139.264 amostras por entrada.
3. Conecte a porta de mensagens `ss` à entrada `print` de um Message Debug ou ao consumidor de máscaras do transceptor.
4. Escolha os parâmetros abaixo e reinicie o diagrama após alterações.

| Parâmetro | Padrão | Uso |
| --- | --- | --- |
| Statistic | `'EDSF'` | Nome exato de um dos dez métodos |
| ModelFile | `''` | Caminho absoluto do MAT exportado para a rede escolhida |
| Branch | `0` | Ramo 0 ou 1 para as redes de uma antena. Os clássicos usam ambos |
| Threshold | `-1.0` | Usa o valor da tabela. Para personalizar, forneça um limiar não negativo, até 1 para redes |

| Statistic | Estatística | Limiar padrão |
| --- | --- | ---: |
| ED | Maior energia entre os dois ramos | 0,25 |
| EDSF | Soma das energias dos ramos | 0,25 |
| GLRT | Maior autovalor dividido pela média aritmética | 1,4983 |
| HRT | Produto da diagonal da matriz amostral dividido pelo determinante | 1,1912 |
| MEHM | Maior autovalor dividido pela média harmônica | 1,9686 |
| MMED | Razão entre o maior e o menor autovalor | 2,9372 |
| MSEE | Razão entre as médias aritmética e geométrica dos autovalores extremos | 1,1558 |
| SimpleNet | Escore de H1 de uma rede com 20 neurônios ocultos | 0,5 |
| DenseNet | Escore de H1 de uma rede densa com 100, 50 e 20 neurônios ocultos | 0,5 |
| CNN | Escore de H1 de uma rede com duas convoluções no eixo de frequência | 0,5 |

Para um escore finito, o canal é ocupado se o valor superar o limiar. No byte de saída, **1 significa livre**. Do bit 0 ao bit 3, os centros são −9, −3, +3 e +9 MHz em relação à sintonia. A saída usa a moda das últimas nove máscaras, confirmação temporal e publicação apenas quando o estado confirmado muda. O histórico começa em 0x0F.

## Exportar e usar as redes

O treino ocorre no [protótipo MATLAB de uma antena](../../MATLAB/SDR_Deep_Learning_Spectrum_Sensing.m). O bloco Python faz inferência. Os pesos dependem do ensaio e precisam ser exportados separadamente. O MAT de curvas ROC não contém esses parâmetros.

No MATLAB, a partir da raiz do repositório, execute os comandos abaixo. Complete a aquisição e o treino antes de chamar o exportador, mantendo as variáveis no workspace.

```matlab
addpath(fullfile(pwd,'Python','TVWS'))
addpath(fullfile(pwd,'MATLAB'))
SDR_Deep_Learning_Spectrum_Sensing
exportar_tvws(netSimple, netDense, netCNN, muFFT, sigmaFFT, fullfile(pwd,'modelos_tvws'))
```

Para usar a CNN, por exemplo, selecione `Statistic = 'CNN'`, aponte `ModelFile` para o caminho completo de `modelos_tvws/CNN.mat` e escolha `Branch = 0`. As demais opções usam `SimpleNet.mat` e `DenseNet.mat`.

Cada arquivo inclui os parâmetros de normalização por bin e oito entradas sintéticas com previsões de referência do MATLAB. Na inicialização, o bloco compara os escores de H1 com essas referências e interrompe o carregamento se houver divergência. Para verificar os três arquivos sem o rádio, abra o Python em `Python/TVWS` e execute

```python
from pathlib import Path
from tvws import NETWORKS, load_model

for name in NETWORKS:
    load_model(Path("../../modelos_tvws") / (name + ".mat"), name)
    print(name, "OK")
```

## Processamento e validação em bancada

- Os clássicos usam 9.210 amostras por ramo e canal. Para as razões matriciais com denominador nulo e energia positiva, o bloco adota a decisão conservadora de ocupado. Uma matriz nula indica ausência de energia.
- As redes usam as primeiras 138.240 amostras de cada quadro de 139.264 para obter 27.648 amostras por canal a 6,144 MS/s. A janela central de N amostras do ramo escolhido passa por FFT, logaritmo decimal da magnitude com piso aditivo de 0,000001 e padronização. N vem do modelo e vale 100 no protótipo padrão.
- O recorte espectral e o ganho do rádio influenciam a distribuição dos atributos. Verifique o ganho e meça as taxas de falso alarme e detecção com capturas representativas do transceptor. Se necessário, treine novamente com o mesmo pré-processamento da operação.
- Para os testes offline, execute `python -m unittest -v` nesta pasta com NumPy e SciPy. Os testes usam tons conhecidos, matrizes com autovalores conhecidos e pesos sintéticos. Para avaliar operação contínua, meça o tempo de processamento por quadro e monitore perdas no SDR. Cada quadro representa aproximadamente 4,53 ms.
