
img = imread('data/sample.jpg');
gray = rgb2gray(img);

edges_canny = edge(gray, 'Canny');

edges_sobel = edge(gray, 'Sobel');

edges_prewitt = edge(gray, 'Prewitt');

figure;
subplot(2,2,1); imshow(gray); title('Original');
subplot(2,2,2); imshow(edges_canny); title('Canny');
subplot(2,2,3); imshow(edges_sobel); title('Sobel');
subplot(2,2,4); imshow(edges_prewitt); title('Prewitt');
sgtitle('Edge Detection Comparison');
