import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'  # Hide informational warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # Quiet round-off errors
os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/home/rapha/tf_gpu/lib/python3.12/site-packages/nvidia/cuda_nvcc'

# DeepLearning.AI - Content-based filtering - Course 3 - week 2
# https://learn.deeplearning.ai/specializations/machine-learning/lesson/cu6l2/deep-learning-for-content-based-filtering
# In this exercise, you will implement content-based filtering using a neural network 
# to build a recommender system for movies. 
#
# # Outline
# - [ 1 - Packages ](#1)
# - [ 2 - Movie ratings dataset ](#2)
# - [ 3 - Content-based filtering with a neural network](#3)
#   - [ 3.1 Training Data](#3.1)
#   - [ 3.2 Preparing the training data](#3.2)
# - [ 4 - Neural Network for content-based filtering](#4)
#   - [ Exercise 1](#ex01)
# - [ 5 - Predictions](#5)
#   - [ 5.1 - Predictions for a new user](#5.1)
#   - [ 5.2 - Predictions for an existing user.](#5.2)
#   - [ 5.3 - Finding Similar Items](#5.3)
#     - [ Exercise 2](#ex02)
# - [ 6 - Congratulations! ](#6)


# ## 1 - Packages <img align="left" src="./images/movie_camera.png"     style=" width:40px;  ">
# We will use familiar packages, NumPy, TensorFlow and helpful routines from [scikit-learn](https://scikit-learn.org/stable/). We will also use [tabulate](https://pypi.org/project/tabulate/) to neatly print tables and [Pandas](https://pandas.pydata.org/) to organize tabular data.

import numpy as np
import numpy.ma as ma
import pandas as pd
import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import tabulate
from recsysNN_utils import *

pd.set_option("display.precision", 1)

def load_data():
    ''' called to load preprepared data for the lab '''
    item_train = genfromtxt('./Movie-ratings/data/content_item_train.csv', delimiter=',')
    user_train = genfromtxt('./Movie-ratings/data/content_user_train.csv', delimiter=',')
    y_train    = genfromtxt('./Movie-ratings/data/content_y_train.csv', delimiter=',')
    
    with open('./Movie-ratings/data/content_item_train_header.txt', newline='') as f:    #csv reader handles quoted strings better
        item_features = list(csv.reader(f))[0]
    
    with open('./Movie-ratings/data/content_user_train_header.txt', newline='') as f:
        user_features = list(csv.reader(f))[0]
    
    item_vecs = genfromtxt('./Movie-ratings/data/content_item_vecs.csv', delimiter=',')

    movie_dict = defaultdict(dict)
    count = 0
    
#    with open('./Movie-ratings/data/movies.csv', newline='') as csvfile:
    with open('./Movie-ratings/data/content_movie_list.csv', newline='') as csvfile:
        reader = csv.reader(csvfile, delimiter=',', quotechar='"')
        for line in reader:
            if count == 0:
                count += 1  #skip header
                #print(line) print
            else:
                count += 1
                movie_id = int(line[0])
                movie_dict[movie_id]["title"] = line[1]
                movie_dict[movie_id]["genres"] = line[2]

    with open('./Movie-ratings/data/content_user_to_genre.pickle', 'rb') as f:
        user_to_genre = pickle.load(f)

    return(item_train, user_train, y_train, item_features, user_features, item_vecs, movie_dict, user_to_genre)


# ## 2 - Movie ratings dataset <img align="left" src="./images/film_rating.png" style=" width:40px;" >
# The data set is derived from the [MovieLens ml-latest-small]
# (https://grouplens.org/datasets/movielens/latest/) dataset. 
# 
# [F. Maxwell Harper and Joseph A. Konstan. 2015. 
# The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS)
# 5, 4: 19:1–19:19. <https://doi.org/10.1145/2827872>]
# 
# The original dataset has roughly 9000 movies rated by 600 users with ratings on a scale of 
# 0.5 to 5 in 0.5 step increments. The dataset has been reduced in size to focus on movies 
# from the years since 2000 and popular genres. The reduced dataset has $n_u = 397$ users, $n_m= 847$ 
# movies and 25521 ratings. For each movie, the dataset provides a movie title, release date, 
# and one or more genres. For example "Toy Story 3" was released in 2010 and has several 
# genres: "Adventure|Animation|Children|Comedy|Fantasy". This dataset contains little information about 
# users other than their ratings. This dataset is used to create training vectors for the neural 
# networks described below. 
# Let's learn a bit more about this data set. The table below shows the top 10 movies ranked by 
# the number of ratings. These movies also happen to have high average ratings. How many of these 
# movies have you watched? 

top10_df = pd.read_csv("./Movie-ratings/data/content_top10_df.csv")
bygenre_df = pd.read_csv("./Movie-ratings/data/content_bygenre_df.csv")

top10_df
bygenre_df


# ## 3 - Content-based filtering with a neural network
# 
# In the collaborative filtering lab, you generated two vectors, 
# a user vector and an item/movie vector whose dot product would predict a rating. 
# The vectors were derived solely from the ratings.   
# 
# Content-based filtering also generates a user and movie feature vector but recognizes 
# there may be other information available about the user and/or movie that may improve the prediction. 
# The additional information is provided to a neural network which then generates the user 
# and movie vector as shown below.
# 
# 
# ### 3.1 Training Data
# The movie content provided to the network is a combination of the original data and some 
# 'engineered features'. Recall the feature engineering discussion and lab from Course 1, 
# Week 2, lab 4. The original features are the year the movie was released and the movie's genre's 
# presented as a one-hot vector. There are 14 genres. The engineered feature is an average rating 
# derived from the user ratings. 
# 
# The user content is composed of engineered features. 
# A per genre average rating is computed per user. 
# Additionally, a user id, rating count and rating average are available but not included in the 
# training or prediction content. They are carried with the data set because they are useful in 
# interpreting data.
# 
# The training set consists of all the ratings made by the users in the data set. 
# Some ratings are repeated to boost the number of training examples of underrepresented genre's. 
# The training set is split into two arrays with the same number of entries, a user array and 
# a movie/item array.  
# 
# Below, let's load and display some of the data.


# Load Data, set configuration variables
item_train, user_train, y_train, item_features, user_features, item_vecs, movie_dict, user_to_genre = load_data()

num_user_features = user_train.shape[1] - 3  # remove userid, rating count and ave rating during training
num_item_features = item_train.shape[1] - 1  # remove movie id at train time
uvs = 3  # user genre vector start
ivs = 3  # item genre vector start
u_s = 3  # start of columns to use in training, user
i_s = 1  # start of columns to use in training, items

print(f"Number of training vectors: {len(item_train)}")

print(pprint_train(user_train, user_features, uvs,  u_s, maxcount=5))

df_user = pd.DataFrame(data=user_train[:5], columns=user_features)
print("\n=== USER TRAINING DATA (TOP 5 ROWS) ===")
print(df_user.to_string(index=False))

df_item = pd.DataFrame(data=item_train[:5], columns=item_features)
print("\n=== ITEM/MOVIE TRAINING DATA (TOP 5 ROWS) ===")
print(df_item.to_string(index=False))

# Some of the user and item/movie features are not used in training. 
# In the table above, the features in brackets "[]" such as the "user id", 
# "rating count" and "rating ave" are not included when the model is trained and used.
# Above you can see the per genre rating average for user 2. 
# Zero entries are genre's which the user had not rated. 
# The user vector is the same for all the movies rated by a user.  
# Let's look at the first few entries of the movie/item array.

print(f"y_train[:5]: {y_train[:5]}")

# The target, y, is the movie rating given by the user. 

# -------------------------------------------
# Above, we can see that movie 6874 is an Action/Crime/Thriller movie released in 2003. 
# User 2 rates action movies as 3.9 on average. 
# MovieLens users gave the movie an average rating of 4. 
# 'y' is 4 indicating user 2 rated movie 6874 as a 4 as well. 
# A single training example consists of a row from both the user and item 
# arrays and a rating from y_train.
# 
# ### 3.2 Preparing the training data
# Recall in Course 1, Week 2, you explored feature scaling as a means of improving convergence. 
# We'll scale the input features using the [scikit learn StandardScaler]
# (https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html). 
# This was used in Course 1, Week 2, Lab 5.  Below, the inverse_transform is also shown to produce 
# the original inputs. We'll scale the target ratings using a Min Max Scaler which scales 
# the target to be between -1 and 1. 
# [scikit learn MinMaxScaler]
# (https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
# --------------------------------------------

# scale training data
item_train_unscaled = item_train
user_train_unscaled = user_train
y_train_unscaled    = y_train

scalerItem = StandardScaler()
scalerItem.fit(item_train)
item_train = scalerItem.transform(item_train)

scalerUser = StandardScaler()
scalerUser.fit(user_train)
user_train = scalerUser.transform(user_train)

scalerTarget = MinMaxScaler((-1, 1))
scalerTarget.fit(y_train.reshape(-1, 1))
y_train = scalerTarget.transform(y_train.reshape(-1, 1))
#ynorm_test = scalerTarget.transform(y_test.reshape(-1, 1))

print(np.allclose(item_train_unscaled, scalerItem.inverse_transform(item_train)))
print(np.allclose(user_train_unscaled, scalerUser.inverse_transform(user_train)))

# --------------------------------------------
# To allow us to evaluate the results, we will split the data into training 
# and test sets as was discussed in Course 2, Week 3. 
# Here we will use [sklean train_test_split]
# (https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html) 
# to split and shuffle the data. Note that setting the initial random state to the same value 
# ensures item, user, and y are shuffled identically.
# -------------------------------------------

item_train, item_test = train_test_split(item_train, train_size=0.80, shuffle=True, random_state=1)
user_train, user_test = train_test_split(user_train, train_size=0.80, shuffle=True, random_state=1)
y_train, y_test       = train_test_split(y_train,    train_size=0.80, shuffle=True, random_state=1)

print(f"movie/item training data shape: {item_train.shape}")
print(f"movie/item test data shape: {item_test.shape}")

# --------------------------------------------------
# ## 4 - Neural Network for content-based filtering
# Now, let's construct a neural network as described in the figure above. 
# It will have two networks that are combined by a dot product. 
# You will construct the two networks. 
# In this example, they will be identical. 
# Note that these networks do not need to be the same. 
# If the user content was substantially larger than the movie content, 
# you might elect to increase the complexity of the user network relative to 
# the movie network. In this case, the content is similar, 
# so the networks are the same.
# 
# - Use a Keras sequential model
#     - The first layer is a dense layer with 256 units and a relu activation.
#     - The second layer is a dense layer with 128 units and a relu activation.
#     - The third layer is a dense layer with `num_outputs` units and a linear or no activation.   
#     
# The remainder of the network will be provided. 
# The provided code does not use the Keras sequential model but instead uses 
# the Keras [functional api](https://keras.io/guides/functional_api/). 
# This format allows for more flexibility in how components are interconnected.
# --------------------------------------------------

num_outputs = 32
tf.random.set_seed(1)

user_NN = tf.keras.models.Sequential([

    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(32)  
])

item_NN = tf.keras.models.Sequential([

    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(32)
])


# create the user input and point to the base network
input_user = tf.keras.layers.Input(shape=(num_user_features,))
vu = user_NN(input_user)
vu = keras.ops.normalize(vu, axis=1)

# create the item input and point to the base network
input_item = tf.keras.layers.Input(shape=(num_item_features,))
vm = item_NN(input_item)
vm = keras.ops.normalize(vm, axis=1)

# compute the dot product of the two vectors vu and vm
output = tf.keras.layers.Dot(axes=1)([vu, vm])

# specify the inputs and output of the model
model = tf.keras.Model([input_user, input_item], output)

model.summary()