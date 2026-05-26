clc;    %Clear Command Window
clear;  %Remove items from workspace, freeing up system memory
warning off %Don't Display warning message
close all hidden

%% input image selection
[filename,pathname]=uigetfile('*.*','Select image'); %Open file selection dialog box
input_image=imread([pathname,filename]);    %Read image from graphics file
input_image = imresize(input_image,[256 256]);
figure;imshow(input_image);title('Input Image')

%% Low frequency image of channel 1 using low pass filter
[M, N] = size(input_image(:,:,1));
FT_img = fft2(double(input_image(:,:,1)));  %fast Fourier transform
D0 = 30;
u = 0:(M-1);
idx = find(u>M/2);  %Find indices and values of nonzero elements
u(idx) = u(idx)-M;
v = 0:(N-1);
idy = find(v>N/2);
v(idy) = v(idy)-N;
[V, U] = meshgrid(v, u);
D = sqrt(U.^2+V.^2);
H = double(D <= D0);
G = H.*FT_img;
output_image = real(ifft2(double(G)));  %Real part of complex number

LFI = cat(3,output_image,input_image(:,:,2),input_image(:,:,3));  %Concatenate arrays (low frequency image)
figure; %Create figure window
imshow(LFI);  %Display image
title('Low Frequency Image');   %Add title
%%
[dehaze,thickness,atmosphericlight] = imreducehaze(LFI,0.9,'Method','approxdcp');  %Reduce atmospheric haze using dark channel prior
figure;imshow(dehaze);title('Dehaze Image using Dark Channel Prior');

%% white balanced Image using white patch retinx
White_image = rgb2lin(dehaze); % linearize gamma corrected RGB values
topPercentile = 70;
illuminant = illumwhite(dehaze,topPercentile);% apply white patch retinx
White_illuminant = chromadapt(White_image,illuminant,'ColorSpace','linear-rgb');% apply  white balance 
whiteImage = lin2rgb(White_illuminant); % taking this white image as second input
figure;imshow(whiteImage);title('White Balanced Image');%Display image and add title
%% high frequency band
[LL,LH,HL,HH]=dwt2(input_image,'db1');  %Single-level discrete 2-D wavelet transform
figure;imshow(HH);title('High Frequency Image')
highfrequency = HH; %selecting high frequency band image
highfrequency = imresize(highfrequency,[M N]);  %Resize image
%% Amplifying High Frequency Image
filter = fspecial('gaussian');
fiteredimage = imfilter(highfrequency,filter);
AHF = (2-1)*highfrequency + highfrequency - fiteredimage;
figure;imshow(AHF);title('Amplified High Frequency Image');

%% enhance image
finalenhanced = whiteImage+uint8(AHF); %final enhanced image
figure;imshow(finalenhanced);title('Final Enhanced Image');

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

%%
matlabroot = pwd;  % Path of the dataset to train the system
datasetpath = fullfile(matlabroot,'CNN Data');
imds = imageDatastore(datasetpath,'IncludeSubfolders',true,'LabelSource','foldernames');

[imdsTrain,imdsValidation] = splitEachLabel(imds,0.7,'randomize'); % Splitting the datastore       

layers = [
    imageInputLayer([256 256 3])  
    convolution2dLayer(3,16,'Padding',1)
    batchNormalizationLayer
    reluLayer    
    maxPooling2dLayer(2,'Stride',2) 
    convolution2dLayer(3,32,'Padding',1)
    batchNormalizationLayer
    reluLayer 
    fullyConnectedLayer(13)
    softmaxLayer
    classificationLayer];

imageSize = layers(1).InputSize;                 % Image size

augmentedTrainingSet = augmentedImageDatastore(imageSize, imdsTrain);       % Resizing the Image batches
augmentedTestSet = augmentedImageDatastore(imageSize, imdsValidation);

% Training Options
options = trainingOptions('sgdm', ...
    'MiniBatchSize', 64, ...
    'MaxEpochs', 20, ...
    'InitialLearnRate', 0.001, ...
    'ValidationData', augmentedTestSet, ...
    'ValidationFrequency', 10, ...
    'Plots', 'training-progress');

% [net, traininfo] = trainNetwork(augmentedTrainingSet, layers, options);  % Training of the system
% 
load net
load traininfo

Ypred = classify(net, NonLocal_img);     
msgbox(char(Ypred));
Accuracy = mean(traininfo.TrainingAccuracy);
fprintf('The classified output is : %f\n',Accuracy)

%%