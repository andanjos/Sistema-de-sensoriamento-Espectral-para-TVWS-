# Sensoriamento espectral para TVWS

Este repositório reúne implementações para investigar a ocupação de canais de TV e identificar espaços em branco no espectro de TV (TV White Spaces, TVWS).

| Pasta | Aplicação | Entradas |
| --- | --- | --- |
| [Python](Python/) | Bloco de sensoriamento do transceptor Brasil 6G no GNU Radio Companion | Dois fluxos I/Q simultâneos |
| [MATLAB](MATLAB/) | Protótipo com USRP B210 e avaliação offline das medições outdoor do Inatel | Rádio para o protótipo ou capturas Parquet e modelos treinados para a avaliação offline |

Cada pasta contém um guia de execução. Para obter uma máscara de canais livres em tempo de execução, consulte o [guia do GNU Radio](Python/README.md). Para comparar curvas ROC, áreas sob as curvas e probabilidades de detecção, consulte o [guia dos experimentos MATLAB](MATLAB/README.md).
