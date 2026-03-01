

img = imread('data/sample.jpg');


template = imread('data/template.jpg');
gray_img = rgb2gray(img);
gray_template = rgb2gray(template);

c = normxcorr2(gray_template, gray_img);
[ypeak, xpeak] = find(c == max(c(:)));

fprintf('Template found at: (%d, %d)\n', xpeak, ypeak);
