%% SDR-Based Deep Learning Spectrum Sensing for TV White Space Applications
% Authors: João Victor Fernandes Borges and Prof. Dr. André Antônio dos Anjos
% Federal University of Uberlandia (UFU), Patos de Minas, Brazil.
% ISDB-T sensing: ED, DenseNet, SimpleNet, and CNN.
% Requires MATLAB, Deep Learning Toolbox, and USRP support.
% Based on the experimental script dated March 13, 2026.
%
% Protótipo de sensoriamento com uma antena. Execute o script completo com
% a B210 conectada e controle o transmissor externo conforme os avisos.
% H0 indica TX desligado e H1 indica TX ligado. Os rótulos decorrem do
% estado informado pelo operador, independentemente da energia recebida.

clc; clear; close all;

%% 0. SDR setup
global rx
SDR = 'B210';     % Single-channel receiver used in the article
SDR_object(SDR);  % Local receiver initialization

%% Initial spectrum check
% Esta FFT de 8192 pontos serve apenas para inspeção. O treinamento usa
% outras capturas e preserva a ordem original dos bins da FFT de N pontos.
[dataInit, ~, overrunInit]  = step(rx);
if overrunInit
    warning('Overrun during initial SDR capture.');
end
SpectrumInit = abs(fftshift(fft(dataInit,8192)));
figure(1);
plot(20*log10(SpectrumInit + 1e-6));
title('Initial spectrum (test capture)');
xlabel('Frequency bin');
ylabel('Magnitude [dB]'); grid on;

%% 1. Acquisition parameters
N             = 100;        % Samples per window
numTrials     = 30000;       % Total trials
SNR_target_dB = 5;         % Target SNR (dB)

% Fraction of H1 trials
pH1 = 0.5;
numTrials_H1 = round(numTrials * pH1);
numTrials_H0 = numTrials - numTrials_H1;

% Match SamplesPerFrame in the local SDR setup
% Mantenha este valor igual a samplesPerFrame em SDR_object. Ele é o
% divisor da energia média por quadro usada para estimar a potência de ruído.
SAMPLES_PER_FRAME = 2^15;   % Noise and SNR estimation

% Preallocate features and scores
dataFFT      = zeros(numTrials, N, 'single');  % FFT log-magnitude
energyScores = zeros(numTrials, 1, 'single');  % Energy detector
labels       = cell(numTrials, 1);             % 'H0' or 'H1'

%% 2. H0 acquisition (TX off)
disp('=== H0 acquisition (TX off) ===');
uiwait(msgbox('Turn off the transmitter (H0), then click OK.','Warning','warn','modal'));

T_ED_H0      = zeros(numTrials_H0,1,'single');  % N-sample statistic
T_ED_H0_full = zeros(numTrials_H0,1,'single');  % Full-frame energy

% Cada chamada fornece um quadro. O script pressupõe quadros completos e
% emite um aviso de overrun sem descartar nem repetir a aquisição.
for i = 1:numTrials_H0
    [data, ~, overrun]  = step(rx);
    if overrun
        warning('Overrun during H0 capture (i = %d).', i);
    end

    % Observation window
    % A energia e as entradas das redes usam as mesmas N amostras complexas.
    % O restante do quadro contribui para a estimativa da potência de ruído.
    x = data(1:N);

    % Energy detection
    e               = sum(abs(x).^2);
    energyScores(i) = e;

    % Noise power estimation
    T_ED_H0(i)      = sum(abs(data(1:N)).^2);         % N samples
    T_ED_H0_full(i) = sum(abs(data).^2);              % Full frame

    % FFT features
    % O piso evita log10(0). A entrada é log-magnitude, sem o fator 20 do gráfico.
    Y = fft(x);
    dataFFT(i,:) = single(log10(abs(Y(1:N)) + 1e-6));

    labels{i} = 'H0';

    if mod(i, 500) == 0
        fprintf('H0: capture %d / %d\n', i, numTrials_H0);
    end

    pause(0.001);  % Acquisition delay
end

% H0 energy histogram
figure(2);
histogram(T_ED_H0, 100);
title('ED statistic under H0 (N samples)');
xlabel('T\_ED\_H0'); ylabel('Count'); grid on;

% Mean noise power per sample
Mean_power_of_noise = mean(T_ED_H0_full) / SAMPLES_PER_FRAME;
fprintf('Estimated mean noise power (H0): %g\n', Mean_power_of_noise);

%% 3. Target SNR adjustment (TX on)
disp('=== Target SNR adjustment (H1) ===');
SNR_current_dB = 1000;  % Initial value
tolerance_dB   = 0.1;   % SNR tolerance (dB)

uiwait(msgbox(sprintf(['Turn on the transmitter (H1).\n\n' ...
    'Adjust TX power until SNR is close to %.2f dB.\n' ...
    'Click OK to start SNR monitoring.'], SNR_target_dB), ...
    'Warning','warn','modal'));

% Ajuste manualmente a potência do TX. O laço termina no primeiro quadro
% dentro da tolerância e não possui limite de tentativas.
while abs(SNR_current_dB - SNR_target_dB) > tolerance_dB
    [data, ~, overrun] = step(rx);
    if overrun
        warning('Overrun during SNR adjustment.');
    end

    % Mean received power per sample
    Prx = mean(abs(data).^2);

    % Estimate SNR from signal-plus-noise power
    % Com ruído estacionário, Prx = Ps + Pn. Subtrair 1 de Prx/Pn estima Ps/Pn.
    % O piso limita a estimativa inferior a -90 dB quando Prx se aproxima de Pn.
    ratio = max(Prx / Mean_power_of_noise - 1, 1e-9); % Positive floor
    SNR_current_dB = 10*log10(ratio);

    fprintf('Target SNR: %.2f dB || Current SNR: %.2f dB\n', SNR_target_dB, SNR_current_dB);

    pause(0.05);  % Adjustment delay
end

fprintf('SNR adjusted to approximately %.2f dB. Starting H1 capture.\n', SNR_target_dB);

%% 4. H1 acquisition (TX on)
disp('=== H1 acquisition (TX on) ===');

SNR_history = zeros(numTrials_H1, 1); % Per-trial SNR (dB)

% Os exemplos H1 ocupam as linhas seguintes às de H0. Durante esta coleta
% a SNR é registrada em todos os quadros, inclusive fora da tolerância.
for k = 1:numTrials_H1
    i = numTrials_H0 + k;  % Global trial index
    [data, ~, overrun]  = step(rx);
    if overrun
        warning('Overrun during H1 capture (i = %d).', i);
    end

    % Monitor received power
    Prx = mean(abs(data).^2);
    ratio = max(Prx / Mean_power_of_noise - 1, 1e-9);
    SNR_current_dB = 10*log10(ratio);

    SNR_history(k) = SNR_current_dB;

    fprintf('H1: trial %d/%d | Target SNR: %.2f dB || Current SNR: %.2f dB\n', ...
        k, numTrials_H1, SNR_target_dB, SNR_current_dB);
    x = data(1:N);

    % Energy detection
    e = sum(abs(x).^2);
    energyScores(i) = e;

    % FFT features
    Y = fft(x);
    dataFFT(i,:) = single(log10(abs(Y(1:N)) + 1e-6));
    labels{i} = 'H1';

    if mod(k, 500) == 0
        fprintf('H1: capture %d / %d completed\n', k, numTrials_H1);
    end
end

% Mean observed SNR in dB (original convention)
% Média aritmética das estimativas em dB, sensível ao piso aplicado acima.
SNR_measured_avg = mean(SNR_history);
fprintf('=== Acquisition complete. Mean measured SNR: %.4f dB ===\n', SNR_measured_avg);

% Categorical labels
labels = categorical(labels, {'H0','H1'});

%% 5. Dataset preparation
numSamplesTotal = numTrials;

% 70% training / 30% testing
% A mesma divisão aleatória por janela vale para todos os métodos. Como a
% partição recebe o total de exemplos, a proporção por classe pode variar.
cv = cvpartition(numSamplesTotal, 'HoldOut', 0.3);
idxTrain = training(cv);
idxTest  = test(cv);

X = dataFFT;  % [numSamples x N]
Y = labels;

XTrain = X(idxTrain, :);
YTrain = Y(idxTrain);
XTest  = X(idxTest, :);
YTest  = Y(idxTest);

% Fit z-score on training data only
% Calcule média e desvio por bin apenas no treino. Reutilizar esses valores
% no teste evita que os dados avaliados influenciem a normalização.
muFFT    = mean(XTrain, 1);          % 1 x N
sigmaFFT = std(XTrain, 0, 1);        % 1 x N
sigmaFFT(sigmaFFT == 0) = 1;         % Avoid division by zero

XTrain_norm = (XTrain - muFFT) ./ sigmaFFT;
XTest_norm  = (XTest  - muFFT) ./ sigmaFFT;

% Format network inputs (N x 1 x 1 x batch)
XTrain_4D = reshape(permute(XTrain_norm, [2 3 4 1]), [N, 1, 1, size(XTrain_norm,1)]); % N x 1 x 1 x numTrain
XTest_4D  = reshape(permute(XTest_norm,  [2 3 4 1]), [N, 1, 1, size(XTest_norm,1)]);  % N x 1 x 1 x numTest

%% 6. DenseNet
% DenseNet é o nome local do perceptron com três camadas ocultas densas.
% O dropout durante o treino reduz a dependência de neurônios específicos.
layersDense = [
    imageInputLayer([N 1 1], 'Name', 'input_dense', 'Normalization', 'none')
    fullyConnectedLayer(100, 'Name', 'fc1_dense')
    reluLayer('Name', 'relu1_dense')
    dropoutLayer(0.2, 'Name', 'drop1_dense')
    fullyConnectedLayer(50, 'Name', 'fc2_dense')
    reluLayer('Name', 'relu2_dense')
    dropoutLayer(0.2, 'Name', 'drop2_dense')
    fullyConnectedLayer(20, 'Name', 'fc3_dense')
    reluLayer('Name', 'relu3_dense')
    dropoutLayer(0.2, 'Name', 'drop3_dense')
    fullyConnectedLayer(2, 'Name', 'fc4_dense')
    softmaxLayer('Name', 'softmax_dense')
    classificationLayer('Name', 'output_dense')
];

optionsDense = trainingOptions('adam', ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 1e-4, ...
    'L2Regularization', 1e-4, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

netDense = trainNetwork(XTrain_4D, YTrain, layersDense, optionsDense);

%% 7. DenseNet evaluation
predictedLabelsDense = classify(netDense, XTest_4D);
testAccuracyDense = sum(predictedLabelsDense == YTest) / numel(YTest);
fprintf('DenseNet test accuracy: %.2f%%\n', testAccuracyDense*100);

% A acurácia usa a classe escolhida. Para a ROC, varie o limiar do escore
% contínuo de H1, segunda categoria na ordem definida em labels.
scoresDense = predict(netDense, XTest_4D);
denseScores = scoresDense(:,2);  % H1 probability
[rocX_dense, rocY_dense, ~, auc_dense] = perfcurve(YTest, denseScores, 'H1');

%% 8. SimpleNet
% Uma única camada oculta de 20 unidades serve de referência de menor porte.
layersSimple = [
    imageInputLayer([N 1 1], 'Name', 'input_simple', 'Normalization', 'none')
    fullyConnectedLayer(20, 'Name', 'fc_simple')
    reluLayer('Name', 'relu_simple')
    fullyConnectedLayer(2, 'Name', 'fc_output_simple')
    softmaxLayer('Name', 'softmax_simple')
    classificationLayer('Name', 'output_simple')
];

optionsSimple = trainingOptions('adam', ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 1e-4, ...
    'L2Regularization', 1e-4, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

netSimple = trainNetwork(XTrain_4D, YTrain, layersSimple, optionsSimple);

%% 9. SimpleNet evaluation
predictedLabelsSimple = classify(netSimple, XTest_4D);
testAccuracySimple = sum(predictedLabelsSimple == YTest) / numel(YTest);
fprintf('SimpleNet test accuracy: %.2f%%\n', testAccuracySimple*100);

scoresSimple = predict(netSimple, XTest_4D);
simpleScores = scoresSimple(:,2);  % H1 probability
[rocX_simple, rocY_simple, ~, auc_simple] = perfcurve(YTest, simpleScores, 'H1');

%% 10. CNN (1D convolution)
% A largura unitária restringe a convolução ao eixo de frequência. Cada
% pooling reduz a resolução nesse eixo antes da classificação binária.
layersCNN = [
    imageInputLayer([N 1 1], 'Name', 'input_cnn', 'Normalization', 'none')
    convolution2dLayer([5,1], 16, 'Padding','same', 'Name','conv1_cnn')
    batchNormalizationLayer('Name','bn1_cnn')
    reluLayer('Name','relu1_cnn')
    maxPooling2dLayer([2,1], 'Stride',[2,1], 'Name','pool1_cnn')
    convolution2dLayer([3,1], 32, 'Padding','same', 'Name','conv2_cnn')
    batchNormalizationLayer('Name','bn2_cnn')
    reluLayer('Name','relu2_cnn')
    maxPooling2dLayer([2,1], 'Stride',[2,1], 'Name','pool2_cnn')
    fullyConnectedLayer(50, 'Name','fc_cnn')
    reluLayer('Name','relu_fc_cnn')
    dropoutLayer(0.2, 'Name','drop_cnn')
    fullyConnectedLayer(2, 'Name','fc_out_cnn')
    softmaxLayer('Name','softmax_cnn')
    classificationLayer('Name','output_cnn')
];

optionsCNN = trainingOptions('adam', ...
    'MaxEpochs', 40, ...
    'MiniBatchSize', 128, ...
    'InitialLearnRate', 1e-4, ...
    'L2Regularization', 1e-4, ...
    'Plots', 'training-progress', ...
    'Verbose', false);

netCNN = trainNetwork(XTrain_4D, YTrain, layersCNN, optionsCNN);

%% 11. CNN evaluation
predictedLabelsCNN = classify(netCNN, XTest_4D);
testAccuracyCNN = sum(predictedLabelsCNN == YTest) / numel(YTest);
fprintf('CNN test accuracy: %.2f%%\n', testAccuracyCNN*100);

scoresCNN = predict(netCNN, XTest_4D);
cnnScores = scoresCNN(:,2);  % H1 probability
[rocX_cnn, rocY_cnn, ~, auc_cnn] = perfcurve(YTest, cnnScores, 'H1');

%% 12. Energy detector evaluation (ED)
[energy_ROC_X, energy_ROC_Y, ~, energy_AUC] = perfcurve(labels(idxTest), energyScores(idxTest), 'H1');

% O limiar da acurácia é o ponto médio das energias médias de treino.
% A ROC acima percorre os escores de teste sem fixar esse limiar.
energyTrain  = energyScores(idxTrain);
labelsTrain  = labels(idxTrain);
meanEnergy_H1 = mean(energyTrain(labelsTrain=='H1'));
meanEnergy_H0 = mean(energyTrain(labelsTrain=='H0'));
energyThreshold = (meanEnergy_H1 + meanEnergy_H0) / 2;

energyLogical = energyScores(idxTest) > energyThreshold;
energyPred    = categorical(double(energyLogical), [0,1], {'H0','H1'});
testAccuracyEnergy = sum(energyPred == YTest) / numel(YTest);
fprintf('ED test accuracy: %.2f%%\n', testAccuracyEnergy*100);

%% 13. Theoretical ED in AWGN

% Linear SNR
SNR_dB = SNR_measured_avg;
gamma = 10^(SNR_dB / 10);     % Linear SNR

% False alarm probability grid
P_fa = linspace(0, 1, 1000);
P_fa_safe = max(min(P_fa, 1 - 1e-12), 1e-12); % Avoid infinite quantiles

% Gaussian approximation
% A aproximação gaussiana considera energia normalizada pelo ruído.
% Sob H0, média N e variância N. Sob H1, os desvios e as médias são
% multiplicados por (1 + gamma). A referência usa a SNR média medida.
lambda_ED = qfuncinv(P_fa_safe) * sqrt(N) + N;
P_d_ED = qfunc((lambda_ED - N * (gamma + 1)) ./ sqrt(N * (gamma + 1)^2));
auc_theoretical_ed = trapz(P_fa, P_d_ED);
%% 14. ROC comparison
figure(3); clf; hold on;
% Plot settings
LW  = 1.5;   % Line width
MS  = 6;     % MarkerSize
FS  = 12;    % FontSize
FS_LGD = 10;
num_markers = 15;
idx = @(x) round(linspace(1, length(x), num_markers));
% Axes
ax = gca;
set(ax, ...
    'Box','on', ...
    'Color',[0.95 0.95 0.95], ...
    'XGrid','on', ...
    'YGrid','on', ...
    'GridLineStyle','--', ...
    'GridAlpha',0.4, ...
    'LineWidth',1.0, ...
    'FontSize',FS, ...
    'TickLabelInterpreter','latex', ...
    'XTick',0:0.1:1, ...
    'YTick',0:0.1:1);
% Experimental ROC curves
% CNN
plot(rocX_cnn, rocY_cnn, '-o', ...
    'LineWidth',LW, 'MarkerSize',MS+1, ...
    'MarkerIndices',idx(rocX_cnn), ...
    'DisplayName', sprintf('CNN (AUC = %.4f)', auc_cnn));
% DenseNet
plot(rocX_dense, rocY_dense, '-d', ...
    'LineWidth',LW, 'MarkerSize',MS, ...
    'MarkerFaceColor','w', ...
    'MarkerIndices',idx(rocX_dense), ...
    'DisplayName', sprintf('DenseNet (AUC = %.4f)', auc_dense));
% SimpleNet
plot(rocX_simple, rocY_simple, '-v', ...
    'LineWidth',LW, 'MarkerSize',MS, ...
    'MarkerFaceColor','w', ...
    'MarkerIndices',idx(rocX_simple), ...
    'DisplayName', sprintf('SimpleNet (AUC = %.4f)', auc_simple));
% Energy detector (ED)
plot(energy_ROC_X, energy_ROC_Y, '--^', ...
    'LineWidth',LW, 'MarkerSize',MS, ...
    'MarkerFaceColor','w', ...
    'MarkerIndices',idx(energy_ROC_X), ...
    'DisplayName', sprintf('ED (AUC = %.4f)', energy_AUC));
% Theoretical ED ROC
plot(P_fa, P_d_ED, '-', 'Color', [0.8500 0.3250 0.0980], 'LineWidth', LW, ...
    'DisplayName', sprintf('ED (theoretical AWGN) (AUC = %.4f)', auc_theoretical_ed));
% Axis labels
xlabel('Probability of false alarm, $P_{\mathrm{fa}}$', ...
    'Interpreter','latex','FontSize',FS);
ylabel('Probability of detection, $P_{\mathrm{d}}$', ...
    'Interpreter','latex','FontSize',FS);
xlim([0 1]);
ylim([0 1]);
% Legend
lgd = legend('show');
set(lgd, ...
    'Location', 'best', ...
    'Interpreter','latex', ...
    'FontSize',FS_LGD, ...
    'Box','on');
hold off;

%% 15. Export results
% A pasta é relativa ao diretório atual. O MAT guarda curvas e parâmetros.
% Para repetir o treino, seriam necessários também os dados e a partição.
outputFolder = 'ED_CNN_mobility';
if ~exist(outputFolder, 'dir')
    mkdir(outputFolder);
end

suggestedName = sprintf('x01_Mobility_%d_N_%d_nT_%d_MeanSNR_%d', ...
    round(SNR_target_dB), N, numTrials, round(SNR_measured_avg));
answer = inputdlg({'Enter the filename (without extension):'}, ...
    'Save results', [1 80], {suggestedName});

if isempty(answer)
    warning('Saving canceled.');
else
    baseName = answer{1};

    % MAT file: ROC curves and experiment parameters.
    matPath = fullfile(outputFolder, [baseName '.mat']);
    save(matPath, ...
        'rocX_dense', 'rocY_dense', 'auc_dense', ...
        'rocX_simple', 'rocY_simple', 'auc_simple', ...
        'rocX_cnn', 'rocY_cnn', 'auc_cnn', ...
        'energy_ROC_X', 'energy_ROC_Y', 'energy_AUC', ...
        'P_fa', 'P_d_ED', 'auc_theoretical_ed', ...
        'SNR_target_dB', 'SNR_measured_avg', 'N', 'numTrials');

    % Text summary.
    txtPath = fullfile(outputFolder, [baseName '.txt']);
    fid = fopen(txtPath, 'w');
    fprintf(fid, '=== RESULTS SUMMARY ===\n');
    fprintf(fid, 'Output folder: %s\n', outputFolder);
    fprintf(fid, 'Date: %s\n', datestr(now));
    fprintf(fid, 'Target SNR: %.2f dB\n', SNR_target_dB);
    fprintf(fid, 'Mean measured SNR: %.4f dB\n', SNR_measured_avg);
    fprintf(fid, 'Samples per window (N): %d\n', N);
    fprintf(fid, 'Trials: %d\n', numTrials);
    fprintf(fid, '--- AUC ---\n');
    fprintf(fid, 'DenseNet: %.4f\n', auc_dense);
    fprintf(fid, 'CNN: %.4f\n', auc_cnn);
    fprintf(fid, 'SimpleNet: %.4f\n', auc_simple);
    fprintf(fid, 'ED: %.4f\n', energy_AUC);
    fprintf(fid, 'Theoretical ED: %.4f\n', auc_theoretical_ed);
    fclose(fid);

    % Tab-separated ROC vectors.
    datPath = fullfile(outputFolder, [baseName '_VECTORS.dat']);
    rocVectors = {rocX_dense, rocY_dense, rocX_cnn, rocY_cnn, ...
                  rocX_simple, rocY_simple, energy_ROC_X, energy_ROC_Y, ...
                  P_fa(:), P_d_ED(:)};
    columnNames = {'Dense_X', 'Dense_Y', 'CNN_X', 'CNN_Y', ...
                   'Simple_X', 'Simple_Y', 'ED_X', 'ED_Y', ...
                   'Theoretical_ED_X', 'Theoretical_ED_Y'};

    % Cada par X/Y tem seu próprio número de limiares. Ignore o preenchimento
    % NaN ao importar cada curva e preserve os pares de uma mesma coluna X e Y.
    maxLength = max(cellfun(@length, rocVectors));
    resultsTable = array2table(nan(maxLength, length(rocVectors)), ...
        'VariableNames', columnNames);
    for k = 1:length(rocVectors)
        currentVector = rocVectors{k};
        resultsTable{1:length(currentVector), k} = currentVector;
    end
    writetable(resultsTable, datPath, 'Delimiter', '\t');

    % MATLAB figure.
    figPath = fullfile(outputFolder, [baseName '.fig']);
    if ishandle(3)
        savefig(figure(3), figPath);
    else
        savefig(gcf, figPath);
    end

    fprintf('Results saved to "%s" (mean SNR: %.2f dB).\n', ...
        outputFolder, SNR_measured_avg);
end

%% Local SDR setup
function SDR_object(SDR)
global rx

assert(strcmpi(SDR,'B210'),'This experiment requires a USRP B210.');

% Experimental receiver settings.
% O canal 1 recebe em 629,143 MHz. A decimação por 5 resulta em 6,144 MS/s.
centerFrequency = 629.143e6;
masterClock = 30.72e6;
sampleRate = masterClock/5;
gain = 5;
samplesPerFrame = 2^15;
decimation = masterClock/sampleRate;

% Detect the receiver without a machine-specific serial number.
devices = findsdru;
assert(~isempty(devices),'No USRP device detected. Check the USB connection.');
devices = devices(strcmpi({devices.Platform},'B210'));
assert(~isempty(devices),'No USRP B210 detected.');
serials = {devices.SerialNum};
serials = serials(~cellfun(@isempty,serials));
assert(~isempty(serials),'No B210 serial number available.');
if numel(serials)>1
    [index,ok] = listdlg('ListString',serials,'SelectionMode','single', ...
        'PromptString','Select the receiving USRP B210');
    assert(ok,'Receiver selection canceled.');
else
    index = 1;
end

% O objeto global rx é usado nas duas hipóteses com o mesmo ganho.
% As amostras chegam em int16 e são entregues ao script em precisão simples.
rx = comm.SDRuReceiver( ...
    'Platform','B210', ...
    'SerialNum',serials{index}, ...
    'ChannelMapping',1, ...
    'CenterFrequency',centerFrequency, ...
    'Gain',gain, ...
    'MasterClockRate',masterClock, ...
    'DecimationFactor',decimation, ...
    'TransportDataType','int16', ...
    'SamplesPerFrame',samplesPerFrame, ...
    'OutputDataType','single');

disp('USRP B210 initialized successfully.');
end
