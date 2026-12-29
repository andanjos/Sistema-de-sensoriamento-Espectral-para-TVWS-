function exportar_tvws(netSimple, netDense, netCNN, muFFT, sigmaFFT, pasta)
% Execute após treinar as redes em SDR_Deep_Learning_Spectrum_Sensing.m.
% A exportação inclui pesos e oito entradas sintéticas para verificar a
% inferência. Nenhuma captura de teste é gravada junto com os parâmetros.
if nargin < 6, pasta = 'modelos_tvws'; end
if ~isfolder(pasta), mkdir(pasta); end
nets = {netSimple, netDense, netCNN};
names = {'SimpleNet','DenseNet','CNN'};
N = numel(muFFT);
stream = RandStream('mt19937ar','Seed',42);
for k = 1:3
    net = nets{k};
    L = net.Layers;
    m = struct();
    m.network = names{k};
    m.mu = single(muFFT(:).');
    m.sigma = single(sigmaFFT(:).');
    assert(all(m.sigma > 0) && numel(m.sigma)==N);
    classes = string(L(end).Classes);
    assert(isequal(classes(:),["H0";"H1"]),'Ordem de classes incompatível.');
    fc = 0;
    conv = 0;
    for j = 1:numel(L)
        layer = L(j);
        if isa(layer,'nnet.cnn.layer.FullyConnectedLayer')
            fc = fc+1;
            m.(sprintf('W%d',fc)) = single(layer.Weights);
            m.(sprintf('b%d',fc)) = single(layer.Bias(:).');
        elseif isa(layer,'nnet.cnn.layer.Convolution2DLayer')
            conv = conv+1;
            W = single(layer.Weights);
            m.(sprintf('conv%d',conv)) = reshape(W,size(W,1),size(W,3),size(W,4));
            m.(sprintf('bias%d',conv)) = single(layer.Bias(:).');
        elseif isa(layer,'nnet.cnn.layer.BatchNormalizationLayer')
            a = layer.Scale ./ sqrt(layer.TrainedVariance + layer.Epsilon);
            b = layer.Offset - layer.TrainedMean .* a;
            m.(sprintf('scale%d',conv)) = single(a(:).');
            m.(sprintf('offset%d',conv)) = single(b(:).');
        end
    end
    assert(fc==2+2*(k==2) && conv==2*(k==3),'Arquitetura incompatível.');
    m.probe = single(randn(stream,8,N));
    scores = predict(net,reshape(m.probe.',[N 1 1 8]),'ExecutionEnvironment','cpu');
    m.reference = single(scores(:,2));
    save(fullfile(pasta,[names{k} '.mat']),'-struct','m','-v7');
end
end
