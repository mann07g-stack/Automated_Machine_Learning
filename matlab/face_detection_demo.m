
img = imread('data/sample_face.jpg');

faceDetector = vision.CascadeObjectDetector();

bboxes = step(faceDetector, img);

detectedImg = insertObjectAnnotation(img, 'rectangle', bboxes, 'Face');

figure;
imshow(detectedImg);
title('Face Detection');
