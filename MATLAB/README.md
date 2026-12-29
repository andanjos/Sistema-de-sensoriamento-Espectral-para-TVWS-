# Sensoriamento espectral em TVWS com MATLAB

Os dois experimentos são independentes. O primeiro coleta dados e treina redes com um canal. O segundo avalia redes já treinadas para dois canais nas medições outdoor do Inatel. Os arquivos gerados pelo primeiro experimento não servem de entrada para o segundo.

## Protótipo com USRP B210

Abra esta pasta no MATLAB. Use Deep Learning Toolbox, Statistics and Machine Learning Toolbox, Communications Toolbox e o suporte para USRP. Conecte a B210 e prepare o transmissor externo. O script limpa as variáveis do workspace e fecha as figuras ao iniciar.

```matlab
SDR_Deep_Learning_Spectrum_Sensing
```

1. Confira o espectro inicial. A configuração em `SDR_object` usa o canal 1, 629,143 MHz, 6,144 MS/s e ganho de 5 dB.
2. Desligue o transmissor antes de confirmar a coleta H0. O padrão é de 15 mil quadros por hipótese. Cada detector usa as primeiras 100 amostras de cada quadro de 32.768 amostras.
3. Ligue o transmissor e ajuste manualmente a potência até a SNR estimada atingir 5 ± 0,1 dB. A coleta H1 começa automaticamente. Acompanhe os avisos de perda de amostras.
4. Após o treino, compare ED, DenseNet, SimpleNet e CNN na mesma partição de teste de 30%. A divisão e o treinamento são aleatórios. Escolha um nome novo para salvar as curvas e o resumo em `ED_CNN_mobility`.

## Medições outdoor do Inatel

Use MATLAB com Deep Learning Toolbox e suporte a `parquetread`. As capturas e os modelos pré-treinados são externos ao repositório. Para cada combinação de rádio e tamanho de janela, são necessários os seguintes arquivos.

| Entrada | Formato esperado |
| --- | --- |
| Capturas | Pastas `static` e `mobile` com arquivos Parquet e colunas `i`, `q`, `i2`, `q2` |
| CNN | `x09_modelos_<radio>_SCOPE_Fixo_N<N>.mat` |
| SCM-NN | `x12_modelo_<radio>_N<N>_SCM-only_seed<semente>.mat` para 20261026, 20261027 e 20261028 |

Os identificadores `b200` e `x300` seguem os nomes da base. Consulte `articlePlan` para os 14 painéis e `loadModels` para os campos e metadados exigidos. O programa verifica se as capturas avaliadas aparecem nos caminhos registrados para treino ou validação.

Para escolher pastas e casos pelos diálogos, execute `Outdoor_Spectrum_Sensing`. Para avaliar dois painéis com caminhos relativos ao diretório atual, use

```matlab
Outdoor_Spectrum_Sensing('dataset','models',["7a","8b"])
```

Cada painel usa 10 mil janelas de calibração H0, 10 mil de teste H0 e 10 mil de teste H1. As duas metades de H0 são separadas antes do recorte. Dentro de cada conjunto, as janelas podem se sobrepor. A referência H0 do B200 é a captura estática run075, identificada pelos autores como ruído apesar do nome `occ1`. No caso móvel B200, interprete a SNR em relação a essa referência estática.

Em `Outdoor_Results_*/<painel>/summary.csv`, compare EDSF, HRT, ECF, CNN e SCM-NN. Os sufixos `01` e `10` indicam alvos de falso alarme de 1% e 10%.

- `PdROC` indica a detecção interpolada na ROC de teste.
- `Pd` e `MeasuredPfa` formam o par observado no teste com o limiar fixado na calibração.
- Para SCM-NN, as métricas representam a média das três inicializações.

O arquivo `results.mat` reúne os escores e parâmetros. As curvas também são exportadas em DAT, FIG e PDF. A referência ideal do ED usa aproximação normal quando N excede 5.000 ou quando a cauda não central não pode ser calculada.
