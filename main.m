clc;    % Clear Command Window
clear;  % Remove items from workspace, freeing up system memory
warning off % Don't Display warning message
close all hidden

%% Input Image Selection
[filename, pathname] = uigetfile('*.*', 'Select image'); % Open file selection dialog box
input_image = imread([pathname, filename]); % Read image from graphics file
input_image = imresize(input_image, [256 256]); % Resize image to 256x256
figure; imshow(input_image); title('Input Image')

%% Low Frequency Image of Channel 1 Using Low Pass Filter
[M, N] = size(input_image(:,:,1));
FT_img = fft2(double(input_image(:,:,1)));  % Fast Fourier Transform
D0 = 30;
u = 0:(M-1);
idx = find(u > M/2);  u(idx) = u(idx) - M;
v = 0:(N-1);
idy = find(v > N/2);
v(idy) = v(idy) - N;
[V, U] = meshgrid(v, u);
D = sqrt(U.^2 + V.^2);
H = double(D <= D0);
G = H .* FT_img;
output_image = real(ifft2(double(G))); % Real part of complex number

LFI = cat(3, output_image, input_image(:,:,2), input_image(:,:,3)); % Concatenate arrays (low frequency image)
figure; imshow(LFI); title('Low Frequency Image')

%% Dehazing Using Dark Channel Prior
[dehaze, thickness, atmosphericlight] = imreducehaze(LFI, 0.9, 'Method', 'approxdcp');
figure; imshow(dehaze); title('Dehaze Image using Dark Channel Prior');

%% White Balanced Image Using White Patch Retinex
White_image = rgb2lin(dehaze); % Linearize gamma corrected RGB values
topPercentile = 70;
illuminant = illumwhite(dehaze, topPercentile); % Apply white patch retinex
White_illuminant = chromadapt(White_image, illuminant, 'ColorSpace', 'linear-rgb'); % Apply white balance 
whiteImage = lin2rgb(White_illuminant); % Convert linear RGB to sRGB
figure; imshow(whiteImage); title('White Balanced Image')

%% High Frequency Band Extraction Using DWT
[LL, LH, HL, HH] = dwt2(input_image, 'db1'); % Single-level discrete 2-D wavelet transform
figure; imshow(HH, []); title('High Frequency Image') 
highfrequency = HH; % Selecting high frequency band image
highfrequency = imresize(highfrequency, [M N]); % Resize image

%% Laplace Decomposition
laplacianFilter = fspecial('laplacian', 0.2); % Create Laplacian filter
laplaceComponent = imfilter(highfrequency, laplacianFilter, 'replicate'); % Apply Laplacian filter
figure; imshow(laplaceComponent, []); title('Laplace Decomposed High Frequency')

%% Amplifying High Frequency Image
filter = fspecial('gaussian');
filteredImage = imfilter(highfrequency, filter);
AHF = (2 - 1) * highfrequency + highfrequency - filteredImage;
figure; imshow(AHF, []); title('Amplified High Frequency Image')

%% Enhance Image
finalenhanced = whiteImage + uint8(AHF); % Final enhanced image
figure; imshow(finalenhanced); title('Final Enhanced Image');

%%
% Adjust contrast using intensity adjustment
RGB2 = imadjust(finalenhanced, stretchlim(finalenhanced), []);
figure;
imshow(RGB2);
title('Contrast Adjusted Image');

% Apply Non-Local Means Filtering for Denoising
[NonLocal_img, estDoS] = imnlmfilt(RGB2);
figure;
imshow(NonLocal_img);
title('Denoised Image using Non-Local Means Filtering');

%% metrics
[Qe, Qs, NIQE, psnrValue] = imageMetrics(NonLocal_img, input_image);

fprintf('The Enhanced PSNR Value is : %.2f dB\n', psnrValue);
fprintf('Entropy: %f\n',Qe);
fprintf('Standard Deviation: %f\n',Qs);
fprintf('Naturalness Image Quality Evaluator: %f\n',NIQE);%%
%%

data = load('gTruth.mat');

S = dir(fullfile('D:\OneDrive - Amrita vishwa vidyapeetham\ASEB\5TH SEM\Publication\project\Underwater Image Enhancement Using Laplace Decomposition\EXTENSION\CODE\Enchanced Data\*.jpg'));
Extract_name = extractfield(S,'name');
Extract_name = Extract_name';
Extract_folder = extractfield(S,'folder');
Extract_folder = Extract_folder';
merge_cell = fullfile(Extract_folder,Extract_name);
merge_cell_table = cell2table(merge_cell);

data_goods = data.gTruth.ROILabelData.imageSequence_EnchancedData.UnderWater_Images;
data_goods = cell2table(data_goods);
trainingData = [merge_cell_table,data_goods];
shuffledIdx = randperm(height(trainingData));
trainingData = trainingData(shuffledIdx,:);

imds = imageDatastore(trainingData.merge_cell);
blds = boxLabelDatastore(trainingData(:,2:end));

ds = combine(imds, blds);

load('Yolov2_lgraph.mat');
lgraph = Yolov2_lgraph.lgraph;
% analyzeNetwork(lgraph);

lgraph.Layers;

options = trainingOptions('sgdm',...
          'InitialLearnRate',0.001,...
          'Verbose',true,...
          'MiniBatchSize',16,...
          'MaxEpochs',100,...
          'Shuffle','never',...
          'VerboseFrequency',30,...
          'CheckpointPath',tempdir);
      
% [detector,info] = trainYOLOv2ObjectDetector(ds,lgraph,options);

load detector
load info

figure
plot(info.TrainingLoss)
grid on
xlabel('Number of Iterations')
ylabel('Training Loss for Each Iteration')

[bboxes,scores,labels] = detect(detector,NonLocal_img);

load net
load traininfo

Ypred = classify(net, NonLocal_img);     
Ypred = char((Ypred));

if(~isempty(bboxes))
    img = insertObjectAnnotation(NonLocal_img,'rectangle',bboxes,Ypred);
end
figure
imshow(img);title('Detected Image');

%%
