
img = imread('data/medical/sample_xray.jpg');
gray = rgb2gray(img);

enhanced = adapthisteq(gray, 'ClipLimit', 0.02);

mask = zeros(size(gray));
mask(50:end-50, 50:end-50) = 1;
segmented = activecontour(gray, mask, 300, 'Chan-Vese');

stats = regionprops(segmented, 'Area', 'Perimeter', 'Eccentricity');

figure;
subplot(1,3,1); imshow(gray); title('Original');
subplot(1,3,2); imshow(enhanced); title('Enhanced');
subplot(1,3,3); imshow(segmented); title('Segmented');
