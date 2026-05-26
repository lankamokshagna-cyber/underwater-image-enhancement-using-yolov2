clear all;close all;clc;
srcFiles = dir('D:\OneDrive - Amrita vishwa vidyapeetham\ASEB\5TH SEM\Publication\project\TK195587 - Underwater Image Enhancement Using Laplace Decomposition\EXTENSION\CODE\Test Data\*.jpg');  % the folder in which ur images exists
for i = 1 : length(srcFiles)
filename = strcat('D:\OneDrive - Amrita vishwa vidyapeetham\ASEB\5TH SEM\Publication\project\TK195587 - Underwater Image Enhancement Using Laplace Decomposition\EXTENSION\CODE\Test Data\',srcFiles(i).name);
input_image = imread(filename);
input_image = imresize(input_image,[256 256]);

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

%%
[dehaze,thickness,atmosphericlight] = imreducehaze(LFI,0.9,'Method','approxdcp');  %Reduce atmospheric haze using dark channel prior

%% white balanced Image using white patch retinx
White_image = rgb2lin(dehaze); % linearize gamma corrected RGB values
topPercentile = 70;
illuminant = illumwhite(dehaze,topPercentile);% apply white patch retinx
White_illuminant = chromadapt(White_image,illuminant,'ColorSpace','linear-rgb');% apply  white balance 
whiteImage = lin2rgb(White_illuminant); % taking this white image as second input
%% high frequency band
[LL,LH,HL,HH]=dwt2(input_image,'db1');  %Single-level discrete 2-D wavelet transform
figure;imshow(HH);title('High Frequency Image')
highfrequency = HH; %selecting high frequency band image
highfrequency = imresize(highfrequency,[M N]);  %Resize image
%% Amplifying High Frequency Image
filter = fspecial('gaussian');
fiteredimage = imfilter(highfrequency,filter);
AHF = (2-1)*highfrequency + highfrequency - fiteredimage;

%% enhance image
finalenhanced = whiteImage+uint8(AHF); %final enhanced image

%%
% Adjust contrast using intensity adjustment
RGB2 = imadjust(finalenhanced, stretchlim(finalenhanced), []);

% Apply Non-Local Means Filtering for Denoising
[NonLocal_img, estDoS] = imnlmfilt(RGB2);
figure;
imshow(NonLocal_img);
title('Denoised Image using Non-Local Means Filtering');

newfilename=fullfile('D:\OneDrive - Amrita vishwa vidyapeetham\ASEB\5TH SEM\Publication\project\TK195587 - Underwater Image Enhancement Using Laplace Decomposition\EXTENSION\CODE\Rough\',srcFiles(i).name);
imwrite(NonLocal_img,newfilename,'png');
end

close all