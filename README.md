# Practice lab: Deep Learning for Content-Based Filtering

    This Lab exercise was used to implement content-based filtering using a neural network to build a recommender system for movies. Initially, the lab runs over Jupter environemnt inside the Deep Learning course from DeepLearning.AI. However, I have manually changed part of the solution presented in the course so I could run that in my local GPU. The goal is . The idea is that I could actively build my hands-on capability in the ML stack by using and configuring the TensorFlow/keras with GPU acceleration via CUDA on Ubuntu/WSL2 and implemented the dual-tower neural network for the content-based filtering using the movies data set.
    
This Lab exercise is part of the training [Deep Learning for content-based filtering from DeepLearning.AI](https://learn.deeplearning.ai/specializations/machine-learning/lesson/cu6l2/deep-learning-for-content-based-filtering).


### 1. Packages:
    
```python
import tensorflow as tf
import keras
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import tabulate
```

### 2. Movie ratings dataset

    The data set is derived from the MovieLens ml-latest-small dataset.

    [F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 19:1–19:19. https://doi.org/10.1145/2827872]

    The original dataset has roughly 9000 movies rated by 600 users with ratings on a scale of 0.5 to 5 in 0.5 step increments. The dataset has been reduced in size to focus on movies from the years since 2000 and popular genres. The reduced dataset has nu=397 users, nm=847 movies and 25521 ratings. 

    For each movie, the dataset provides a movie title, release date, and one or more genres. For example "Toy Story 3" was released in 2010 and has several genres: "Adventure|Animation|Children|Comedy|Fantasy". This dataset contains little information about users other than their ratings. This dataset is used to create training vectors for the neural networks. 

    About this data set. The table below shows the top 10 movies ranked / organized from MAX to MIN number of ratings, given by the USERS. These movies also happen to have high average ratings. How many of these movies have you watched?

    movie id |	num ratings	| ave rating |	title |	genres
    0	4993	    198	      4.1	  Lord of the Rings: The Fellowship of the Ring,...	Adventure|Fantasy
    1	5952	    188	      4.0	  Lord of the Rings: The Two Towers, The	Adventure|Fantasy
    2	7153	    185	      4.1	  Lord of the Rings: The Return of the King, The	Action|Adventure|Drama|Fantasy
    3	4306	    170	      3.9	  Shrek	Adventure|Animation|Children|Comedy|Fantasy|Ro...
    4	58559	    149	      4.2	  Dark Knight, The	Action|Crime|Drama
    5	6539	    149	      3.8	  Pirates of the Caribbean: The Curse of the Bla...	Action|Adventure|Comedy|Fantasy
    6	79132	    143	      4.1	  Inception	Action|Crime|Drama|Mystery|Sci-Fi|Thriller
    7	6377	    141	      4.0	  Finding Nemo	Adventure|Animation|Children|Comedy
    8	4886	    132	      3.9	  Monsters, Inc.	Adventure|Animation|Children|Comedy|Fantasy
    9	7361	    131	      4.2	  Eternal Sunshine of the Spotless Mind	Drama|Romance|Sci-Fi

    The next table shows information sorted by genre. The number of ratings per genre vary substantially. Note that a movie may have multiple genre's so the sum of the ratings below is larger than the number of original ratings.

        genre |	num movies |	ave rating/genre |	ratings per genre
    0	Action	    321	        3.4	                10377
    1	Adventure	234	        3.4	                8785
    2	Animation	76	        3.6	                2588
    3	Children	69	        3.4	                2472
    4	Comedy	    326	        3.4	                8911
    5	Crime	    139	        3.5	                4671
    6	Documentary	13	        3.8	                280
    7	Drama	    342	        3.6	                10201
    8	Fantasy	    124	        3.4	                4468
    9	Horror	    56	        3.2	                1345
    10	Mystery	    68	        3.6	                2497
    11	Romance	    151	        3.4	                4468
    12	Sci-Fi	    174	        3.4	                5894
    13	Thriller	245	        3.4	                7659


