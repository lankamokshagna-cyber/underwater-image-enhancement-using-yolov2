function [Qe, Qs, NIQE, psnrValue] = imageMetrics(NonLocal_img, input_image)

Qe = entropy(NonLocal_img);
Qs = std(mean(single(NonLocal_img(:,:,1)))/100);
NIQE = niqe(NonLocal_img);
psnrValue = psnr(NonLocal_img, input_image,3556);

end
