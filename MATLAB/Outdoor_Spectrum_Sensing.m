function Outdoor_Spectrum_Sensing(datasetRoot, modelRoot, panels)
% Multi-Antenna Spectrum Sensing for TV White Spaces: Experimental
% Evaluation Under Real-World Propagation and Mobility Conditions
% Authors: João Victor Fernandes Borges and Prof. Dr. André Antônio dos Anjos
% Federal University of Uberlandia (UFU), Patos de Minas, Brazil.
% Offline evaluation of EDSF, HRT, ECF, CNN, and SCM-NN.
% Requires two-channel I/Q Parquet captures and pretrained x09/x12 MAT files.
% Run Outdoor_Spectrum_Sensing or pass datasetRoot, modelRoot, and panels.
% Example: Outdoor_Spectrum_Sensing('dataset','models',["7a","8b"])
%
% Avaliação offline das medições outdoor do Inatel em dois ramos de recepção.
% datasetRoot contém static e mobile. modelRoot contém as redes treinadas.
% panels seleciona as linhas de articlePlan. Sem argumentos, use os diálogos.
% Cada painel gera uma pasta com métricas, escores, curvas e figuras.

%% Configuration
% K vale separadamente para calibração H0, teste H0 e teste H1. batchSize
% limita a quantidade de janelas simultâneas em memória durante a inferência.
K = 10000;                    % Windows per test class and calibration
batchSize = 24;
targetPfa = [0.01 0.10];
% As sementes identificam três modelos já treinados. A agregação abaixo
% usa as três colunas 5:7, na mesma ordem dos arquivos x12.
seeds = 20261026:20261028;
methods = ["EDSF","HRT","ECF","CNN","SCM-NN"];
plan = articlePlan();

if nargin < 1 || isempty(datasetRoot)
    datasetRoot = uigetdir(pwd,'Select dataset (static and mobile)');
    if isequal(datasetRoot,0), return; end
end
if nargin < 2 || isempty(modelRoot)
    modelRoot = uigetdir(pwd,'Select root containing x09 and x12 model MAT files');
    if isequal(modelRoot,0), return; end
end
assert(isfolder(fullfile(datasetRoot,'static')) && ...
       isfolder(fullfile(datasetRoot,'mobile')), 'Invalid dataset root.');
assert(isfolder(modelRoot),'Invalid model root.');

if nargin < 3 || isempty(panels)
    options = [cellstr(plan.Panel); {'Custom capture selection'}];
    [selection,ok] = listdlg('PromptString','Select paper panels or a custom case', ...
        'ListString',options,'SelectionMode','multiple', ...
        'InitialValue',1:height(plan),'ListSize',[340 300]);
    if ~ok, return; end
    if any(selection==height(plan)+1)
        assert(isscalar(selection),'Select only the custom option for custom evaluation.');
        plan = customPlan(datasetRoot);
        if isempty(plan), return; end
    else
        plan = plan(selection,:);
    end
else
    panels = string(panels);
    assert(all(ismember(panels,plan.Panel)), 'Unknown figure panel.');
    plan = plan(ismember(plan.Panel,panels),:);
end

% O plano registra os caminhos relativos e N para rastrear cada avaliação.
outputRoot = fullfile(pwd,['Outdoor_Results_' datestr(now,'yyyymmdd_HHMMSS')]);
mkdir(outputRoot);
writetable(plan,fullfile(outputRoot,'evaluation_plan.csv'));

%% Experimental evaluation
for k = 1:height(plan)
    caseData = plan(k,:);
    N = caseData.N;
    radio = caseData.Radio;
    fprintf('\nCase %s | %s | N=%d\n',caseData.Panel,radio,N);
    h0File = fullfile(datasetRoot,caseData.H0);
    h1Files = split(caseData.H1,';');
    h1Paths = fullfile(datasetRoot,h1Files);
    assert(isfile(h0File) && all(isfile(h1Paths)), 'Missing I/Q capture.');
    assert(~any(strcmpi(caseData.H0,h1Files)) && ...
        numel(unique(lower(h1Files)))==numel(h1Files),'Repeated capture.');

    [cnn,scm] = loadModels(modelRoot,radio,N,seeds,[caseData.H0;h1Files]);

    % Split H0 before windowing; calibration and test never share samples.
    [x,y] = readIQ(h0File);
    mid = floor(numel(x)/2);
    % Os índices são inícios de janelas. Delimitar os segmentos antes de escolher
    % os inícios impede que uma janela de calibração alcance a metade de teste.
    calIdx = windowStarts(1,mid,N,K);
    testIdx = windowStarts(mid+1,numel(x),N,K);
    [cal,calPower] = scoreWindows(x,y,calIdx,N,batchSize,cnn,scm);
    [h0,~] = scoreWindows(x,y,testIdx,N,batchSize,cnn,scm);
    p0 = segmentPower(x,y,mid+1,numel(x));
    clear x y

    % All H1 captures share the same total test-window budget.
    % Distribua o resto pelas primeiras capturas. Já a potência para SNR é
    % ponderada pelo número de amostras de cada arquivo, independentemente de K.
    counts = repmat(floor(K/numel(h1Paths)),numel(h1Paths),1);
    counts(1:mod(K,numel(h1Paths))) = counts(1:mod(K,numel(h1Paths)))+1;
    assert(all(counts>0),'Too many H1 captures.');
    h1 = zeros(K,5+numel(seeds));
    h1PowerSum = zeros(1,2);
    h1SampleCount = 0;
    cursor = 1;
    for j = 1:numel(h1Paths)
        [x,y] = readIQ(h1Paths(j));
        ids = windowStarts(1,numel(x),N,counts(j));
        rows = cursor:cursor+counts(j)-1;
        h1(rows,:) = scoreWindows(x,y,ids,N,batchSize,cnn,scm);
        cursor = cursor+counts(j);
        h1PowerSum = h1PowerSum + numel(x)*segmentPower(x,y,1,numel(x));
        h1SampleCount = h1SampleCount + numel(x);
        clear x y
    end

    % ECF: equal-weight fusion of normalized energy and coherence.
    % Estime em H0 a escala de potência de cada ramo e depois os parâmetros
    % dos dois atributos da fusão. Congele essas estimativas nos dois testes.
    ecf.p0 = mean(calPower,1);
    assert(all(isfinite(ecf.p0) & ecf.p0>0),'Invalid H0 noise power.');
    calEC = [mean(cal(:,1:2)./ecf.p0,2),cal(:,4)];
    ecf.mu = mean(calEC,1);
    ecf.sigma = max(std(calEC,0,1),1e-12);
    scCal = finalScores(cal,ecf);
    scH0 = finalScores(h0,ecf);
    scH1 = finalScores(h1,ecf);

    % Reference SNR is measured on raw samples, not overlapping windows.
    % O terceiro valor usa a razão calculada após somar as potências lineares.
    % O denominador vem da segunda metade de H0, separada da calibração.
    p1 = h1PowerSum/h1SampleCount;
    snrDb = [estimateSNR(p1(1),p0(1)),estimateSNR(p1(2),p0(2)), ...
             estimateSNR(sum(p1),sum(p0))];
    if radio=="b200" && contains(caseData.H1,"mobile/")
        warning('Mobile B200 uses the designated static H0; SNR is relative to this baseline.');
    end

    %% ROC, AUC and detection probabilities
    % SCM-NN uses the mean of three seed-specific ROC curves.
    roc = cell(1,5);
    auc = zeros(5,1);
    partialAUC = zeros(5,1);
    pdROC = zeros(5,2);
    pdCal = zeros(5,2);
    pfaCal = zeros(5,2);
    % PdROC é lida na curva de teste. Pd e MeasuredPfa usam um limiar obtido
    % apenas da calibração. A taxa observada pode diferir do alvo nominal.
    for m = 1:4
        [roc{m},auc(m)] = empiricalROC(scH0(:,m),scH1(:,m));
        [pdCal(m,:),pfaCal(m,:)] = calibratedMetrics(scCal(:,m),scH0(:,m),scH1(:,m),targetPfa);
    end
    % Cada inicialização produz sua própria curva e seus próprios limiares.
    % A média é feita nas métricas, sem combinar as probabilidades das redes.
    [roc{5},auc(5),seedAUC] = meanROC(scH0(:,5:7),scH1(:,5:7));
    seedPd = zeros(numel(seeds),2);
    seedPfa = seedPd;
    for s = 1:numel(seeds)
        [seedPd(s,:),seedPfa(s,:)] = calibratedMetrics( ...
            scCal(:,4+s),scH0(:,4+s),scH1(:,4+s),targetPfa);
    end
    pdCal(5,:) = mean(seedPd,1);
    pfaCal(5,:) = mean(seedPfa,1);
    for m = 1:5
        partialAUC(m) = integrateROC(roc{m}(:,1),roc{m}(:,2),0.10);
        pdROC(m,:) = pdAtPfa(roc{m},targetPfa);
    end
    % A área parcial cobre Pfa de 0 a 0,10. Dividi-la por 0,10 fornece a
    % detecção média nesse intervalo para interpolação linear por trechos.
    summary = table(methods',auc,partialAUC,partialAUC/0.10, ...
        pdROC(:,1),pdROC(:,2),pdCal(:,1),pfaCal(:,1),pdCal(:,2),pfaCal(:,2), ...
        'VariableNames',{'Method','AUC','PartialAUC','NormalizedPartialAUC', ...
        'PdROC_01','PdROC_10','Pd_01','MeasuredPfa_01','Pd_10','MeasuredPfa_10'});
    disp(summary);

    %% Ideal ED reference curves
    theory = struct();
    % A sessão é inferida pelas duas primeiras pastas. A referência ideal usa
    % as SNRs por ramo arredondadas em dB. O gráfico exibe a estimativa conjunta.
    sameSession = all(sessionOf(caseData.H0)==sessionOf(h1Files));
    if sameSession && all(isfinite(snrDb(1:2)))
        [pf,pd] = theoreticalED(N,round(snrDb(1:2)),'awgn');
        theory.AWGN = [pf,pd];
        [pf,pd] = theoreticalED(N,round(snrDb(1:2)),'rayleigh');
        theory.Rayleigh = [pf,pd];
    else
        warning('Ideal ED omitted: invalid per-branch SNR or different capture sessions.');
    end

    %% Export
    dirOut = fullfile(outputRoot,char(caseData.Panel));
    mkdir(dirOut);
    writetable(summary,fullfile(dirOut,'summary.csv'));
    for m = 1:5
        name = replace(methods(m),'-','_');
        writetable(array2table(roc{m},'VariableNames',{'Pfa','Pd'}), ...
            fullfile(dirOut,name+'.dat'),'FileType','text','Delimiter','tab');
    end
    theoryNames = fieldnames(theory);
    for j = 1:numel(theoryNames)
        name = theoryNames{j};
        writetable(array2table(theory.(name),'VariableNames',{'Pfa','Pd'}), ...
            fullfile(dirOut,['ED_' name '.dat']),'FileType','text','Delimiter','tab');
    end
    save(fullfile(dirOut,'results.mat'),'caseData','N','radio','K','methods', ...
        'seeds','seedAUC','ecf','snrDb','summary','scCal','scH0','scH1','roc','theory');
    fig = figure('Name',char(caseData.Panel),'Color','w');
    hold on; grid on; box on;
    for m = 1:5
        plot(roc{m}(:,1),roc{m}(:,2),'LineWidth',1.5, ...
            'DisplayName',sprintf('%s (AUC = %.3f)',methods(m),auc(m)));
    end
    for j = 1:numel(theoryNames)
        name = theoryNames{j};
        xy = theory.(name);
        plot(xy(:,1),xy(:,2),'--','LineWidth',1.2,'DisplayName',['Ideal ED ' name]);
    end
    xlabel('Probability of false alarm, P_{fa}');
    ylabel('Probability of detection, P_d');
    title(sprintf('%s | N = %d | SNR = %.2f dB',upper(radio),N,snrDb(3)));
    axis([0 1 0 1]); legend('Location','best');
    savefig(fig,fullfile(dirOut,'ROC.fig'));
    exportgraphics(fig,fullfile(dirOut,'ROC.pdf'),'ContentType','vector');
end
fprintf('\nResults saved in %s\n',outputRoot);
end

%% Local functions
function [cnn,scm] = loadModels(root,radio,N,seeds,testFiles)
% Cada par (rádio, N) exige uma CNN e três SCM-NN. Use a classe H1 salva
% em cada rede para localizar seu escore mesmo se a ordem das classes mudar.
cnnPath = findModel(root,sprintf('x09_modelos_%s_SCOPE_Fixo_N%d.mat',radio,N));
cnn = load(cnnPath,'netCNN','muFFT','sigFFT','metadata');
assert(lower(string(cnn.metadata.radio))==radio && cnn.metadata.N==N && ...
    isequal(size(cnn.muFFT),[1 N 2]) && isequal(size(cnn.sigFFT),[1 N 2]) && ...
    all(isfinite(cnn.muFFT(:))) && all(isfinite(cnn.sigFFT(:)) & cnn.sigFFT(:)>0), ...
    'Invalid CNN model: %s',cnnPath);
checkTrainingCaptures(cnn.metadata,testFiles);
cnn.h1 = find(string(cnn.netCNN.Layers(end).Classes)=="H1");
assert(isscalar(cnn.h1),'CNN H1 class missing.');
scm = struct('net',{},'mu',{},'sigma',{},'h1',{});
for s = 1:numel(seeds)
    path = findModel(root,sprintf('x12_modelo_%s_N%d_SCM-only_seed%d.mat',radio,N,seeds(s)));
    t = load(path,'metadata','indicesFeatures','muEntrada','sigmaEntrada','netPDDHybrid');
    assert(lower(string(t.metadata.radio))==radio && t.metadata.N==N && ...
        t.metadata.semente==seeds(s) && string(t.metadata.variante)=="SCM-only" && ...
        isequal(t.indicesFeatures,2*N+(43:48)),'Invalid SCM-NN model: %s',path);
    checkTrainingCaptures(t.metadata,testFiles);
    scm(s).net = t.netPDDHybrid;
    scm(s).mu = reshape(t.muEntrada,1,6);
    scm(s).sigma = reshape(t.sigmaEntrada,1,6);
    scm(s).h1 = find(string(scm(s).net.Layers(end).Classes)=="H1");
    assert(isscalar(scm(s).h1) && all(isfinite(scm(s).mu)) && ...
        all(isfinite(scm(s).sigma) & scm(s).sigma>0),'Invalid SCM-NN normalization.');
end
end

function path = findModel(root,name)
% Dê prioridade ao caminho direto. A busca recursiva exige um único resultado.
path = fullfile(root,name);
if isfile(path), return; end
files = dir(fullfile(root,'**',name));
assert(numel(files)==1,'Expected exactly one %s under the model root; found %d.',name,numel(files));
path = fullfile(files.folder,files.name);
end

function checkTrainingCaptures(metadata,testFiles)
% Compare caminhos relativos e sufixos de caminhos absolutos para detectar
% reutilização de capturas listadas no treino ou na validação.
assert(isfield(metadata,'pares'),'Model lacks training-capture metadata.');
used = lower(replace([string(metadata.pares.caminho_H0); ...
                      string(metadata.pares.caminho_H1)],"\","/"));
testFiles = lower(replace(string(testFiles),"\","/"));
for k = 1:numel(testFiles)
    assert(~any(used==testFiles(k) | endsWith(used,"/"+testFiles(k))), ...
        'Test capture used in training or validation: %s',testFiles(k));
end
end

function [x,y] = readIQ(path)
% Cada linha representa um instante comum aos dois ramos complexos.
t = parquetread(path,'SelectedVariableNames',{'i','q','i2','q2'});
x = complex(single(t.i),single(t.q));
y = complex(single(t.i2),single(t.q2));
assert(iscolumn(x) && isequal(size(x),size(y)) && ...
    all(isfinite(x)) && all(isfinite(y)),'Invalid I/Q data: %s',path);
end

function ids = windowStarts(first,last,N,K)
% O último início válido deixa exatamente N amostras até last. Inícios
% distintos podem ficar separados por menos de N e compartilhar amostras.
lastStart = last-N+1;
assert(lastStart-first+1>=K,'Capture too short for %d distinct windows of N=%d.',K,N);
if K==1, ids=first; else, ids=round(linspace(first,lastStart,K)); end
assert(all(diff(ids)>0) && ids(1)>=first && ids(end)+N-1<=last);
% Overlapping windows are not statistically independent.
end

function [raw,power] = scoreWindows(x,y,starts,N,batchSize,cnn,scm)
% Columns: branch powers, HRT, coherence, CNN, three SCM scores.
raw = zeros(numel(starts),5+numel(scm));
power = zeros(numel(starts),2);
for k = 1:batchSize:numel(starts)
    rows = k:min(k+batchSize-1,numel(starts));
    % Cada linha de ids reúne N instantes consecutivos de uma mesma janela.
    ids = reshape(starts(rows),[],1)+(0:N-1);
    a = reshape(x(ids),numel(rows),N);
    b = reshape(y(ids),numel(rows),N);
    u = double(a); v = double(b);
    % pa e pb são as diagonais da matriz amostral e c é o termo cruzado.
    % A razão de Hadamard divide o produto das diagonais pelo determinante.
    % Para potências positivas, 1 - 1/HRT equivale a 
    % c
    % ²/(pa*pb) sem os pisos.
    pa = mean(abs(u).^2,2);
    pb = mean(abs(v).^2,2);
    c = mean(u.*conj(v),2);
    hrt = pa.*pb./max(pa.*pb-abs(c).^2,realmin);
    coherence = max(0,min(1,1-1./max(hrt,1)));
    power(rows,:) = double([mean(abs(a).^2,2),mean(abs(b).^2,2)]);

    % A FFT percorre as colunas de cada janela. A CNN recebe os dois ramos
    % como canais de uma entrada N x 1 x 2, com o lote na quarta dimensão.
    ft = zeros(numel(rows),N,2,'single');
    ft(:,:,1) = single(log10(abs(fft(a,[],2))+1e-6));
    ft(:,:,2) = single(log10(abs(fft(b,[],2))+1e-6));
    ft = (ft-cnn.muFFT)./cnn.sigFFT;
    inputCNN = reshape(permute(ft,[2 3 1]),[N 1 2 numel(rows)]);
    cnnProbs = predict(cnn.netCNN,inputCNN,'MiniBatchSize',numel(rows));
    raw(rows,1:5) = [pa,pb,hrt,coherence,max(0,min(1,double(cnnProbs(:,cnn.h1))))];

    % Preserve a ordem dos seis atributos do treino em precisão simples. São
    % quatro logaritmos (potências A, B, soma e razão A/B), a diferença relativa
    % e o módulo da correlação normalizada. O último atributo não está ao quadrado.
    e = realmin('single');
    pA = mean(abs(a).^2,2); pB = mean(abs(b).^2,2);
    total = pA+pB; cross = mean(a.*conj(b),2);
    features = [log10(pA+e),log10(pB+e),log10(total+e), ...
        log10((pA+e)./(pB+e)),(pA-pB)./max(total,e), ...
        min(1,abs(cross)./sqrt(max(pA.*pB,e)))];
    for s = 1:numel(scm)
        normalized = (features-scm(s).mu)./scm(s).sigma;
        probs = predict(scm(s).net,normalized,'MiniBatchSize',numel(rows), ...
                       'ExecutionEnvironment','cpu');
        raw(rows,5+s) = max(0,min(1,double(probs(:,scm(s).h1))));
    end
end
assert(all(isfinite(raw(:))),'Nonfinite detector score.');
end

function scores = finalScores(raw,p)
% EDSF soma potências. ECF dá pesos iguais à energia média normalizada
% e à coerência após padronizar ambas com os parâmetros de calibração.
% Saída por linha: EDSF, HRT, ECF, CNN e uma coluna por semente SCM-NN.
energy = mean(raw(:,1:2)./p.p0,2);
z = ([energy,raw(:,4)]-p.mu)./p.sigma;
scores = [sum(raw(:,1:2),2),raw(:,3),0.5*(z(:,1)+z(:,2)),raw(:,5:end)];
end

function [curve,auc] = empiricalROC(h0,h1)
% Varra os escores do maior para o menor. Conte todos os empates juntos
% para que a ordem das observações empatadas não altere a área da ROC.
[values,order] = sort([h0(:);h1(:)],'descend');
positive = order>numel(h0);
fp = cumsum(~positive); tp = cumsum(positive);
last = [find(diff(values)~=0);numel(values)];
curve = [0 0; fp(last)/numel(h0),tp(last)/numel(h1)];
auc = trapz(curve(:,1),curve(:,2));
end

function [curve,auc,seedAUC] = meanROC(h0,h1)
% Average vertical ROC bounds at every empirical false-alarm count.
% Preserve os dois extremos dos saltos verticais. Quando um empate pula
% contagens de falsos alarmes, interpole entre os extremos adjacentes.
n0 = size(h0,1);
grid = (0:n0)';
lower = zeros(n0+1,size(h0,2)); upper = lower;
seedAUC = zeros(1,size(h0,2));
for s = 1:size(h0,2)
    [xy,seedAUC(s)] = empiricalROC(h0(:,s),h1(:,s));
    fp = round(xy(:,1)*n0); pd = xy(:,2);
    first = [true;diff(fp)~=0]; last = [diff(fp)~=0;true];
    nodes = fp(first); low = pd(first); high = pd(last);
    lower(nodes+1,s) = low; upper(nodes+1,s) = high;
    for j = reshape(find(diff(nodes)>1),1,[])
        between = (nodes(j)+1:nodes(j+1)-1)';
        v = high(j)+(between-nodes(j))/(nodes(j+1)-nodes(j))*(low(j+1)-high(j));
        lower(between+1,s) = v; upper(between+1,s) = v;
    end
end
pf = repelem(grid/n0,2);
pd = reshape([mean(lower,2),mean(upper,2)].',[],1);
curve = [pf,pd];
curve = curve([true;any(diff(curve,1,1)~=0,2)],:);
auc = trapz(curve(:,1),curve(:,2));
assert(abs(auc-mean(seedAUC))<1e-10,'Mean ROC AUC mismatch.');
end

function [pd,pfa] = calibratedMetrics(cal,h0,h1,targets)
% O quantil empírico usa a correção K+1. O teste estrito atribui a H0
% as amostras com escore exatamente igual ao limiar.
sorted = sort(double(cal(:)));
pd = zeros(size(targets)); pfa = pd;
for j = 1:numel(targets)
    idx = min(numel(sorted),max(1,ceil((numel(sorted)+1)*(1-targets(j)))));
    threshold = sorted(idx);
    pd(j) = mean(h1>threshold);
    pfa(j) = mean(h0>threshold);
end
end

function pd = pdAtPfa(curve,targets)
% Para cada abscissa repetida, retenha o maior Pd antes da interpolação.
[x,~,group] = unique(curve(:,1),'sorted');
y = accumarray(group,curve(:,2),[],@max);
pd = max(0,min(1,interp1(x,y,targets,'linear')));
end

function area = integrateROC(pf,pd,limit)
% Feche o último trapézio exatamente no limite da área parcial.
use = find(pf<limit);
x = pf(use); y = pd(use);
next = find(pf>=limit,1);
if pf(next)==limit
    x(end+1)=limit; y(end+1)=pd(next);
else
    y(end+1)=y(end)+(limit-x(end))*(pd(next)-y(end))/(pf(next)-x(end));
    x(end+1)=limit;
end
area=trapz(x,y);
end

function p = segmentPower(x,y,first,last)
% Acumule energia em blocos para evitar converter toda a captura para double.
energy = [0 0];
for k = first:1000000:last
    stop = min(k+999999,last);
    a = double(x(k:stop)); b = double(y(k:stop));
    energy = energy+[sum(abs(a).^2),sum(abs(b).^2)];
end
p = energy/(last-first+1);
end

function value = estimateSNR(p1,p0)
% Se o excesso de potência for nulo ou negativo, a SNR em dB fica indefinida.
if ~isfinite(p0) || ~isfinite(p1) || p0<=0 || p1<=p0
    value = NaN;
else
    value = 10*log10((p1-p0)/p0);
end
end

function session = sessionOf(paths)
% Exemplo de chave de sessão após uniformizar os separadores: static/02.
paths = string(paths);
session = strings(size(paths));
for j = 1:numel(paths)
    p = split(replace(paths(j),"\","/"),"/");
    if numel(p)>=2, session(j)=p(1)+"/"+p(2); end
end
end

function [pf,pd] = theoreticalED(N,snrDb,mode)
% Ideal noise-normalized ED; independent block-Rayleigh branches.
gamma = 10.^(double(snrDb(:)).'/10);
pf = unique([0;logspace(-5,log10(.1),240).';.01;.10;linspace(.102,1,170).']);
pd = zeros(size(pf)); pd(end)=1;
% Dois ramos com N amostras complexas fornecem 4N graus de liberdade.
% A cauda central sob H0 fixa o limiar para cada probabilidade de falso alarme.
df = 4*N;
threshold = 2*gammaincinv(pf(2:end-1),2*N,'upper');
exact = exist('ncx2cdf','file')==2 && N<=5000;
if strcmp(mode,'awgn')
    pd(2:end-1) = noncentralTail(threshold,df,2*N*sum(gamma),exact);
else
    % Para dois ganhos de potência exponenciais unitários independentes, a soma
    % t é gama de forma 2 e a fração u do primeiro ramo é uniforme em [0,1].
    % A quadratura calcula a média da detecção condicional sobre t e u.
    [t,wt] = laguerreNodes(34);
    [u,wu] = uniformNodes(22);
    [tt,uu] = ndgrid(t,u);
    [wwt,wwu] = ndgrid(wt,wu);
    lambda = 2*N*tt(:).*(gamma(1)*uu(:)+gamma(2)*(1-uu(:)));
    weights = wwt(:).*tt(:).*wwu(:);
    weights = weights/sum(weights);
    for j = 2:numel(pf)-1
        pd(j) = sum(weights.*noncentralTail(threshold(j-1),df,lambda,exact));
    end
end
pd = cummax(max(0,min(1,pd)));
end

function p = noncentralTail(threshold,df,lambda,exact)
% Use a cauda não central quando disponível para N até 5000. Nos demais
% casos ou em falha numérica, aproxime por uma normal com os mesmos momentos.
if exact
    try
        p = ncx2cdf(threshold,df,lambda,'upper');
        assert(all(isfinite(p(:))));
    catch
        p = 0.5*erfc((threshold-(df+lambda))./sqrt(4*(df+2*lambda)));
    end
else
    p = 0.5*erfc((threshold-(df+lambda))./sqrt(4*(df+2*lambda)));
end
p = max(0,min(1,p));
end

function [x,w] = laguerreNodes(n)
% Gauss-Laguerre integra com peso exp(-t). O fator t entra em weights.
i = (0:n-1)';
J = diag(2*i+1)+diag((1:n-1)',1)+diag((1:n-1)',-1);
[V,D] = eig(J); [x,order] = sort(diag(D));
w = (V(1,order)').^2;
end

function [u,w] = uniformNodes(n)
% Transporte a quadratura de Gauss-Legendre para a uniforme em [0,1].
i = (1:n-1)'; b = i./sqrt(4*i.^2-1);
J = diag(b,1)+diag(b,-1);
[V,D] = eig(J); [x,order] = sort(diag(D));
u = (x+1)/2; w = (V(1,order)').^2;
end

function plan = articlePlan()
% Cada linha associa painel, N, identificador do rádio e caminhos H0/H1.
% Os nomes b200 e x300 devem coincidir com as pastas e os modelos salvos.
[b200,x300static,x300mobile] = baselines();
rows = {
    "7a",10000,"x300",x300static,"static/02/run014/x300/sample_0_occ1_sig-dtv_pwr-90.70_pwr2-91.80_rxg27.00.parquet";
    "7b",10000,"b200",b200,"static/02/run013/b200/sample_0_occ1_sig-dtv_pwr-90.70_pwr2-91.80_rxg86.00.parquet";
    "8a",500,"b200",b200,"static/02/run054/b200/sample_0_occ1_sig-dtv_pwr-113.00_pwr2-109.00_rxg86.00.parquet";
    "8b",5000,"b200",b200,"static/02/run054/b200/sample_0_occ1_sig-dtv_pwr-113.00_pwr2-109.00_rxg86.00.parquet";
    "9a",500,"x300",x300static,"static/02/run059/x300/sample_0_occ1_sig-dtv_pwr-113.00_pwr2-109.00_rxg27.00.parquet";
    "9b",5000,"x300",x300static,"static/02/run059/x300/sample_0_occ1_sig-dtv_pwr-113.00_pwr2-109.00_rxg27.00.parquet";
    "10a",10000,"b200",b200,"static/02/run069/b200/sample_0_occ1_sig-dtv_pwr-116.00_pwr2-112.00_rxg86.00.parquet";
    "10b",30000,"b200",b200,"static/02/run069/b200/sample_0_occ1_sig-dtv_pwr-116.00_pwr2-112.00_rxg86.00.parquet";
    "11a",10000,"x300",x300static,"static/02/run074/x300/sample_0_occ1_sig-dtv_pwr-119.00_pwr2-115.00_rxg27.00.parquet";
    "11b",30000,"x300",x300static,"static/02/run074/x300/sample_0_occ1_sig-dtv_pwr-119.00_pwr2-115.00_rxg27.00.parquet";
    "12a",500,"b200",b200,"static/02/run084/b200/sample_0_occ1_sig-dtv_pwr-107.00_pwr2-103.00_rxg86.00.parquet";
    "12b",500,"b200",b200,"mobile/02/run032/b200/sample_0_occ1_sig-dtv_pwr-104.20_pwr2-105.00_rxg86.00.parquet";
    "13a",1000,"x300",x300static,"static/02/run056/x300/sample_0_occ1_sig-dtv_pwr-113.00_pwr2-109.00_rxg27.00.parquet";
    "13b",1000,"x300",x300mobile,"mobile/02/run035/x300/sample_0_occ1_sig-dtv_pwr-107.20_pwr2-108.00_rxg27.00.parquet"
};
plan = table(string(rows(:,1)),cell2mat(rows(:,2)),string(rows(:,3)), ...
    string(rows(:,4)),string(rows(:,5)),'VariableNames',{'Panel','N','Radio','H0','H1'});
end

function [b200,x300static,x300mobile] = baselines()
% B200 run075 was confirmed as noise despite its occ1 label.
% O caso móvel b200 também usa esta referência estática. A comparação
% entre sessões diferentes impede a geração da curva ideal nesse caso.
b200 = "static/02/run075/b200/sample_0_occ1_sig-dtv_pwr-119.00_pwr2-115.00_rxg86.00.parquet";
x300static = "static/02/H0_baseline_2/run001/x300/sample_0_occ0_sig-noise_pwr-98.00_pwr2-98.00_rxg27.00.parquet";
x300mobile = "mobile/02/H0_baseline_mobile_10km_h_02_afternoon/run001/x300/sample_0_occ0_sig-noise_pwr-99.00_pwr2-99.00_rxg27.00.parquet";
end

function plan = customPlan(root)
% A seleção personalizada conserva as referências H0 e verifica cenário,
% rádio e ganho dos arquivos H1. Os caminhos ficam relativos a datasetRoot.
plan = table();
radios = ["b200","x300"]; scenarios = ["static","mobile"];
Ns = [50 100 500 1000 5000 10000 30000];
[i,ok] = listdlg('ListString',cellstr(scenarios),'SelectionMode','single','PromptString','Scenario');
if ~ok, return; end
scenario = scenarios(i);
[i,ok] = listdlg('ListString',cellstr(radios),'SelectionMode','single','PromptString','Receiver');
if ~ok, return; end
radio = radios(i);
[i,ok] = listdlg('ListString',cellstr(string(Ns)),'SelectionMode','single','PromptString','Window length N');
if ~ok, return; end
N = Ns(i);
[b200,static,mobile] = baselines();
if radio=="b200", h0=b200; gain="86.00";
elseif scenario=="static", h0=static; gain="27.00";
else, h0=mobile; gain="27.00"; end
[files,folder] = uigetfile(fullfile(root,scenario,'02','*.parquet'), ...
    'Select H1 capture(s)','MultiSelect','on');
if isequal(files,0), return; end
if ischar(files), files={files}; end
prefix = strip(replace(string(char(java.io.File(char(root)).getCanonicalPath())),"\","/"),'right','/')+"/";
h1 = strings(numel(files),1);
for j = 1:numel(files)
    path = replace(string(char(java.io.File(fullfile(folder,files{j})).getCanonicalPath())),"\","/");
    assert(startsWith(path,prefix),'Capture outside dataset.');
    h1(j) = extractAfter(path,strlength(prefix));
    assert(startsWith(h1(j),scenario+"/") && contains(h1(j),"/"+radio+"/") && ...
        contains(h1(j),"_occ1_") && endsWith(h1(j),"_rxg"+gain+".parquet"),'Invalid H1 capture.');
end
plan = table("custom",N,radio,h0,strjoin(h1,";"), ...
    'VariableNames',{'Panel','N','Radio','H0','H1'});
end
