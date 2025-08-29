# Perceptron from Scratch in Logistic Regression

This project is about **understanding and implementing the Perceptron algorithm from scratch** and comparing its results with Logistic Regression using `scikit-learn`.  
The goal is to see how a perceptron separates linearly separable data compared to logistic regression.

---

## 📚 Libraries Used
- **NumPy** → for numerical operations  
- **Matplotlib** → for visualization  
- **Scikit-learn** → for data generation and Logistic Regression  

---

## 🔎 Steps of the Project

### 1. Data Preparation
- Created a dataset using `make_classification` with:
  - **100 samples**
  - **2 features**
  - **2 classes**
  - Random state = **41**
- Plotted the two classes to visually check if they are **linearly separable**.

---

### 2. Perceptron Implementation (From Scratch)
- Defined a **perceptron function**.
- Added an extra **1 at index 0** of each `x` row to handle the **intercept (bias)** term.
- Initialized **weights** according to the number of columns in the dataset.
- Set the loop to run **1000 iterations**:
  - In each iteration:
    1. Picked a **random row** from the dataset.  
    2. Calculated `ŷ (y-hat)` = dot product of **weights × features**.  
    3. Passed `ŷ` through a **step function**:  
       - Return `0` if value < 1  
       - Return `1` if value ≥ 1  
    4. Updated weights using the formula:  
       ```
       weights = weights + learning_rate × (y_actual - y_hat) × row
       ```
- After all iterations:
  - Returned **weights[0] as intercept**.  
  - Remaining weights as **coefficients** of the decision boundary.

---

### 3. Line Equation
- Calculated the line equation:
  - **Slope (m)** = `-a / b`  
  - **Intercept (c)** = `c / b`  
- Plotted this line → it successfully separated the data into two classes.

---

### 4. Logistic Regression (Sklearn)
- Imported `LogisticRegression` from `sklearn`.
- Fitted the same dataset into Logistic Regression.
- Plotted the Logistic Regression decision boundary.
- Observed the difference:
  - **Perceptron line** → Lies on the boundary of the data.  
  - **Logistic Regression line** → Passes through the middle of the two classes.

---

## ⚖️ Observations
- The **Perceptron** stops improving once the data points are correctly classified.  
  - It only separates the classes with a straight line but doesn’t optimize further.  
- **Logistic Regression**, on the other hand, keeps improving by considering both **misclassified and correctly classified points**, which is why its line appears more balanced.

---

## 🚀 Next Step
- To overcome perceptron’s limitation, we need to implement the **Sigmoid Function**.  
- This will allow the model to handle probabilities and improve learning beyond just separation.  
- Next project → **Implement Logistic Regression from scratch using Sigmoid**.

---

## 📊 Final Output
- Scatter plot of data points with perceptron decision line.  
- Comparison plot showing logistic regression’s decision line vs perceptron’s decision line.

---

## ✅ Learning Outcome
- Understood how **Perceptron works** in binary classification.  
- Learned why **Logistic Regression is more robust** compared to a simple perceptron.  
- Prepared the ground for implementing **Logistic Regression with Sigmoid** in future.

