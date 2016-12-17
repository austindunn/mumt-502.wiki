This code was developed for a Senior Project in Music Technology (MUMT 502) at McGill University completed by Austin Dunn. The idea behind the project came from a suggestion by project supervisor Prof. Ichiro Fujinaga. The goal of the project is to train a TensorFlow model to analyze an audio clip of a pre-determined set of people talking and to provide statistics on how long each person spoke. My focus was on the debates that took place in 2016 between presidential candidates Hillary Clinton and Donald Trump. Below, I'll comment on my experience developing and training the model, as well as applying it on a longer audio file.

### The data

Much of my decisions regarding data parameters were inspired by a paper on Automatic Tagging Using Deep Convolutional Neural Networks by Keunwoo Choi, Gyorgy Fazekas and Mark Sandler, though two other papers* were also used for reference. In at least two of these papers, spectrogram images are calculated from short segments of audio data (the third paper does not clearly state that it uses spectrogram image data, just that the spectrograms are calculated). These spectrogram images are then passed into neural networks for training and testing. In Choi et al's paper, a frame size and hop size of 256 was used, on clips that totalled 29.1 seconds, or 1,366 frames in length. Using math, I discerned a sample rate of 12,017.04 as follows:
```
1,366 frames * frame size 256     = 349,696 samples total
349,696 samples / 29.1 seconds    = 12,017.04 samples each second
```
From here, I thought that I may want a frame size and hop size that fit neatly of which there were a whole number in each second. So in my implementation, I bumped up the sample rate to 12,032 as 12,032 samples / a frame size of 256 = 47 frames per second. I stuck with a matching frame size and hop size of 256 samples (as in the paper), as such values would yield what I believed would be a sufficient amount of training data from relatively short segments of audio. For instance, a single minute of audio data would yield 60*47 = 2,820 spectrograms.

<sub>*Specifically, _Exploring Data Augmentation For Improved Singing Voice Detection With Neural Networks_ by Jan Schlüter and Thomas Grill, and _Temporal Pooling And Multiscale Learning For Automatic Annotation And Ranking Of Music Audio_ by Philippe Hamel, Simon Lemieux, Yoshua Bengio and Douglas Eck</sub>

### Training the net

Initially, I used pylab as an interface to Python library matplotlib to create and save spectrogram images using `specgram()`, then would edit these images using PIL (Python Imaging Library) to get rid of whitespace produced around the image. This approach, however, left me with large images that made for slow training once introduced to my neural net. To solve this issue of speed, I used PIL's `resize()` function to trim the image down to 256 x 256 pixels. Once this was done, training went from taking half a day to within half an hour.

In the aforementioned models, accuracy tests performed on a separate set of testing data would generally yield results within the range of 55% - 70% for a two-class problem (Hillary vs. Donald). To improve upon these scores, Ichiro suggested that I cut out any 'noise' (which, in this case, means any spectrograms calculated from silent portions of the audio recording). To remove silences, I analyzed the debate recording that I was using to generate training and testing data, and found that the frames in which the candidates were saying vowels would generally have average sample values greater than 1000. In light of that, I starting ignoring any frames that had an average sample value of less than 1000. With this change, I suddenly started getting accuracy results north of 90%. A plot of various test details with the accuracy yielded by that test is below. Each test is labelled according to the following scheme: [# samples per class per training loop] / [# training loops] / [# classes] / [amplitude filtered?]

![](https://github.com/austindunn/mumt-502/blob/master/plot-data/graph_12_15_2016.png)

### Analyzing audio

To begin analyzing longer recordings, I used TensorFlow's `Saver` class, which comes with `save()` and `restore()` functions that allow you to save and restore trained models for later use. I would save each model with a config file that stores the necessary tensor sizes, names of the classes and the number of classes. Once the model is restored, it is fed the same types of spectrograms (i.e. same frame size for FFT, same image dimensions) for each frame with an average sample value above the threshold of 1000. 

One thing I had in mind as I was training my model, is that once I was using it to examine longer audio recordings frame-by-frame, I could 'smooth out' any incorrect predictions by analyzing the predictions that fall either before or after. To account for the surrounding predictions, I used a Python's `collections.deque()` class, which behaves like a circular queue - when a new value is introduced and the `deque` is at maximum capacity, the oldest value is popped to make room for the new one. The `deque` is filled with prediction values from the beginning of the recording. The analysis program begins making its final predictions for each frame after the `deque` is half-full (i.e. there is a delay in making predictions), and finishes 10 loops after all predictions have been made. This delay exists so that the analysis program accounts for both past and future predictions, in case of a change of speaker. To make a final prediction, the mode of the predictions `deque` is taken.

From preliminary tests I've done on this system (using a deque size of 20), it works near perfectly in making its predictions, although it is quite slow: about 15 minutes to analyze 1 minute of a recording at my sample rate of 12032 and hop size/frame rates of 256 samples. I ran a test on the full first debate, intending to check the results against statistics collected by ABC (Trump speaks for 45:03, Hillary for 41:50), but unfortunately it crashed in the last minute to my great frustration. 

### Looking forward

