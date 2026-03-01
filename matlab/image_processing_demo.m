
img = imread('data/sample.jpg');
gray = rgb2gray(img);

filtered_gauss = imgaussfilt(gray, 2);

filtered_med = medfilt2(gray, [5 5]);

equalized = histeq(gray);

level = graythresh(gray);
binary = imbinarize(gray, level);

se = strel('disk', 5);
dilated = imdilate(binary, se);
eroded = imerode(binary, se);
opened = imopen(binary, se);
closed = imclose(binary, se);

figure;
subplot(2,3,1); imshow(gray); title('Original');
subplot(2,3,2); imshow(filtered_gauss); title('Gaussian');
subplot(2,3,3); imshow(equalized); title('Hist Eq');
subplot(2,3,4); imshow(binary); title('Otsu');
subplot(2,3,5); imshow(dilated); title('Dilated');
subplot(2,3,6); imshow(opened); title('Opened');
