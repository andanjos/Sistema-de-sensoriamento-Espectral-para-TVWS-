# Sensoriamento espectral do transceptor Brasil 6G

O [bloco de sensoriamento](Brasil6GTransceiver_SpectrumSensingBlock.py) recebe dois fluxos complexos simultâneos, avalia quatro canais de TV e publica um byte que indica quais estão livres. O arquivo contém a classe `blk` para uso no GNU Radio Companion (GRC). A aquisição de amostras e o tratamento da mensagem ficam a cargo do restante do diagrama.

## Como integrar no GNU Radio Companion

1. No ambiente Python do GRC, confira se estão disponíveis GNU Radio, PMT, NumPy e pandas. Use NumPy 1.x compatível com o ambiente. O código original utiliza `np.complex_`, ausente no NumPy 2.x. O bloco também importa pandas ao carregar.
2. Insira um **Embedded Python Block**, abra o editor, substitua o modelo pelo conteúdo completo do arquivo `.py` e salve. O bloco deve aparecer como **Spectrum Sensing**.
3. Conecte dois fluxos complexos de 32 bits por componente, alinhados no tempo e amostrados a 30,72 MS/s por ramo. A frequência central deve ficar no centro da faixa de 24 MHz de interesse.
4. Defina o parâmetro `Statistic` como uma das strings da tabela abaixo, por exemplo `'EDSF'`. Respeite as maiúsculas. Reinicie o diagrama após a troca para que o construtor selecione o limiar correspondente.
5. Ligue a porta de mensagens `ss` à entrada `print` de um bloco **Message Debug** para inspecionar as atualizações. O bloco não possui saída de amostras.

## Detectores

Para cada canal, as linhas de Y representam os dois ramos. Os métodos matriciais usam R = YYᴴ/N, em que N é o número de amostras por ramo após a reamostragem. O canal é declarado ocupado quando a estatística supera o limiar.

| Statistic | Estatística ou regra de decisão | Limiar original |
| --- | --- | ---: |
| EDSF | Energia total dos dois ramos, com uma única decisão | 0,25 |
| ED | Energia por ramo, com ocupação se pelo menos um ramo superar o limiar | 0,25 |
| GLRT | Maior autovalor de R dividido pela média aritmética dos autovalores | 1,4983 |
| HRT | Produto dos elementos da diagonal de R dividido pelo determinante de R | 1,1912 |
| MEHM | Maior autovalor dividido pela média harmônica dos autovalores | 1,9686 |
| MMED | Maior autovalor dividido pelo menor | 2,9372 |
| MSEE | Média aritmética dos autovalores extremos dividida pela média geométrica dos extremos | 1,1558 |

Esses limiares são fixos. Ao mudar o ganho, a escala das amostras ou a configuração do receptor, meça a taxa de falso alarme com o transmissor desligado e recalibre os limiares para o ensaio. Evite ramos idênticos ou permanentemente nulos nos testes matriciais, pois R pode se tornar singular.

## Processamento e saída

Cada chamada consome 139.264 amostras por ramo, cerca de 4,53 ms de sinal. O bloco calcula a FFT, extrai quatro faixas de 6 MHz e mantém 9.210 bins por faixa antes da IFFT. A matriz resultante tem oito linhas, duas por canal.

A porta `ss` publica uma PDU com metadados `PMT_NIL` e um vetor de um byte sem sinal. **Bit 1 indica canal livre e bit 0 indica canal ocupado.** O primeiro canal extraído corresponde ao bit menos significativo.

| Byte | Bits 3 a 0 | Canais livres na ordem de extração |
| --- | --- | --- |
| `0x0F` | 1111 | Todos |
| `0x05` | 0101 | Primeiro e terceiro |
| `0x00` | 0000 | Nenhum |

A cada quadro, o bloco escolhe a máscara mais frequente entre as últimas nove, com desempate pelo menor valor. O histórico começa com nove máscaras `0x0F`. Dois registros intermediários confirmam as mudanças antes da publicação. Uma máscara estável não gera mensagens repetidas.

## Verificação em bancada

- Com EDSF e entradas de baixa energia, observe a indicação inicial. Aguarde a renovação do histórico antes de interpretar o estado.
- Injete um tom por vez no centro de cada faixa e registre qual bit muda. A ordem de deslocamento da FFT no código é `[2, 1, 0, 3]`. Confira especialmente o quarto canal antes de associar os bits às frequências físicas.
- Se não houver atualização, confira o tamanho dos buffers das duas entradas, a conexão da porta `ss` e se houve mudança da máscara após a confirmação.

O diagrama completo do transceptor e a configuração do SDR são externos a esta pasta.

### Limitação observada no quarto canal

Em teste isolado de `do_resampling`, foram aplicados aos dois ramos tons complexos unitários de 139.264 amostras a 30,72 MS/s. Os tons em −9, −3 e +3 MHz apareceram nas saídas 1, 2 e 3, respectivamente. O tom em +9 MHz apresentou energia praticamente nula nas quatro saídas. O último deslocamento de três larguras de canal seleciona uma faixa circular da FFT com centro em +15,72 MHz, equivalente a −15 MHz nessa taxa de amostragem.

A sequência original foi preservada. Até validar o mapeamento, não use o quarto bit para concluir que a faixa centrada em +9 MHz está livre. O teste utilizou NumPy com o alias legado de tipo complexo simulado e interfaces GNU Radio e PMT simuladas, sem SDR físico.
