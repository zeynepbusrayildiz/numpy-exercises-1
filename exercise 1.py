NUMPY STUDIES
▬▬▬▬▬▬▬▬▬▬▬▬▬

1)Create a 3d array of shape (2, 2, 2), containing 8 values. Access individual elements and slices.

import numpy as np                               #importing numpy and using it as "np"

arr_3d = np.array([[[5,6],[0,2]],[[1,3],[8,7]]]) #creating an array of shape (2,2,2)

print("3D Array:\n",arr_3d)                      #printing the array

                                                 #accessing individual elements
print("Element at (0,0,0):",arr_3d[0,0,0])
print("Element at (0,0,1):",arr_3d[0,0,1])
print("Element at (0,1,0):",arr_3d[0,1,0])
print("Element at (0,1,1):",arr_3d[0,1,1])
print("Element at (1,0,0):",arr_3d[1,0,0])
print("Element at (1,0,1):",arr_3d[1,0,1])
print("Element at (1,1,0):",arr_3d[1,1,0])
print("Element at (1,1,1):",arr_3d[1,1,1])

▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

2)Rewrite the relu function using np.maximum. Check that it works on both a single value and on an array of values.

import numpy as np                               #importing numpy and using it as "np"

def relu_numpy(x):                               #np.maximum() is a function which returns the higher value.
  return np.maximum(0, x)                        #by using it as (0, x), negative values are set to 0 while positive values stay the same. 

print(relu_numpy(np.array([1, -3, 2.5])))        #output: array(1. ,0., 2.5)

▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

3) Rewrite the Euclidean norm of a vector (1d array) using NumPy (without for loop).

import numpy as np                               #importing numpy and using it as "np"

def euclidean_norm_numpy(x):                     #euclidean norm is the length of a vector, calculated by taking each point's square then adding them all together, finally taking the squareroot of this sum.
  return np.sqrt(np.sum(np.square(x)))

my_vector = np.array([0.5, -1.2, 3.3, 4.5])      #an array is defined.
euclidean_norm_numpy(my_vector)                  #output: np.float64(5.729746940310715), np.float64 is the data type.
                                                 #((0.5)^2 + (-1.2)^2 + (3.3)^2 + (4.5)^2)^(1/2) = 5.729746940310715
												 
▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

4) Write a function that computes the Euclidean norms of a matrix (2d array) in a row-wise fashion. Hint: use the axis argument of np.sum.

import numpy as np                               #importing numpy and using it as "np"

def euclidean_norm_2d(X):
  return np.sqrt(np.sum(np.square(X), axis=1))   #axis=1 means sum everything on this row and repeat the same action for all rows
                                                 #after finding the squares of the elements in each row, it is all summed by axis argument.
my_matrix = np.array([[0.5, -1.2, 4.5],          #a 2D array is defined.
                      [-3.2, 1.9, 2.7]])

euclidean_norm_2d(my_matrix)                     #output: array([4.68401537, 4.59782557])

▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

5) Compute the mean value of the features in the iris dataset. Hint: use the axis argument on np.mean.

import numpy as np                               #importing numpy and using it as "np"
from sklearn.datasets import load_iris           #importing the dataset

X, y = load_iris(return_X_y=True)

mean_features = np.mean(X, axis=0)               #calculating mean for each column

print(mean_features)                             #printing the means
                                                 #output: [5.84333333 3.05733333 3.758      1.19933333]

▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

6) Using a for loop and a conditional, write a function that returns the maximum value in a vector.

def vector_maximum(vector):                      #defining the function
    max_val = vector[0]                          #first element is assigned as maximum value
    
    for v in vector:
        if v > max_val:                          #if a value v is greater than the current maximum value
            max_val = v                          #then it is the new maximum value
    
    return max_val                               #maximum value is returned
	
▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬▬

7) Do the following:
1-Create an 3x4 (3 rows x 4 columns) pandas DataFrame in which the columns are named Eleanor, Chidi, Tahani, and Jason. Populate each of the 12 cells in the DataFrame with a random integer between 0 and 100, inclusive.
2-Output the following:
►the entire DataFrame
►the value in the cell of row #1 of the Eleanor column
3-Create a fifth column named Janet, which is populated with the row-by-row sums of Tahani and Jason.

import pandas as pd                              #importing pandas and using it as "pd"
import numpy as np                               #importing numpy and using it as "np"

df = pd.DataFrame(                               #creating a dataframe
    np.random.randint(0, 101, (3,4)),
    columns=['Eleanor','Chidi','Tahani','Jason'] #a table with the given column names, 3 rows and 4 columns, random numbers between 0-100
)

print("Entire DataFrame:")
print(df)                                        #printing the dataframe table

print("\nValue at row #1, Eleanor column:")
print(df.loc[1, 'Eleanor'])                      #printing the value in the cell of first row of the Eleanor column

df['Janet'] = df['Tahani'] + df['Jason']         #adding a new col named Janet, which is the row sums of Tahani and Jason
print("\nDataFrame with Janet column:")          
print(df)                                        #printing the updated dataframe