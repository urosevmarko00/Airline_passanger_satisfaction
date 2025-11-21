import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, \
    ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from mlxtend.feature_selection import SequentialFeatureSelector


dataset_train = pd.read_csv("train.csv")
dataset_test = pd.read_csv("test.csv")

dataset_train.drop(dataset_train.columns[0], axis=1, inplace=True)
dataset_test.drop(dataset_test.columns[0], axis=1, inplace=True)

dataset = pd.concat([dataset_train,dataset_test])

numerical_columns = []
for i in dataset.columns:
    if dataset[i].dtype != 'object':
        numerical_columns.append(i)
numerical_columns.remove('id')

correlation_matrix = dataset[numerical_columns].corr()

plt.figure(5).suptitle("Ciljani atribut u odnosu na neke nezavisne prom.")

plt.subplot(221)
sns.countplot(x='Gender', hue='satisfaction', data=dataset)

plt.subplot(222)
sns.countplot(x='Class', hue='satisfaction', data=dataset)

plt.subplot(223)
plt.xticks(np.arange(0, 1500+1, 250))
plt.xlim([0, 1500])
sns.countplot(x='Flight Distance', hue='satisfaction', data=dataset)

plt.subplot(224)
plt.xlim([20, 50])
plt.xticks(np.arange(20, 51, 5))
sns.countplot(x='Age', hue='satisfaction', data=dataset)

plt.figure(1).suptitle("Kasnjenje polaska u odnosu na udaljenost")
sns.scatterplot(x='Flight Distance', y='Departure Delay in Minutes', data=dataset)


plt.figure(3, figsize=(10, 10))
plt.figure(3).suptitle("Matrica korelacija za numericke podatke")
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", linewidth=.5)

numerical_columns.remove('Arrival Delay in Minutes')



print(dataset.columns)
print()
print(dataset.dtypes)
print()

for i in dataset.columns:
    if dataset[i].dtypes == 'object':
        print(i)
        print(dataset[i].unique())

print()
dataset.info()
print()

print(dataset.isna().sum())
print()


dataset.drop(['id', 'Gender', 'Customer Type', 'Type of Travel', 'Arrival Delay in Minutes'], axis=1, inplace=True)

'''Kodiranje podataka'''
Encoder = LabelEncoder()
dataset['satisfaction'] = Encoder.fit_transform(dataset['satisfaction'])
dataset['Class'] = Encoder.fit_transform(dataset['Class'])

#print(dataset.describe().T)
for row in dataset.itertuples():
    if row[18] > 600:
        dataset.drop(axis=0, inplace=True, index=row[0])

plt.figure(2).suptitle("Kasnjenje polaska u odnosu na udaljenost (bez anomalija)")
sns.scatterplot(x='Flight Distance', y='Departure Delay in Minutes', data=dataset)

'''desired_width = 320
pd.set_option('display.width', desired_width)
np.set_printoptions(linewidth=desired_width)
pd.set_option('display.max_columns',9)
print(dataset.describe().T)
'''

plt.figure(4, figsize=(10, 10))
plt.figure(4).suptitle("Matrica korelacija svih pod")
sns.heatmap(dataset.drop(['satisfaction'],axis=1).corr(), annot=True, fmt=".2f", linewidth=.5)

y = dataset['satisfaction']
X = dataset.drop(['satisfaction'], axis=1)

'''MODEl'''

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y)

'''Decision Tree'''
feat_names = []
stablo = DecisionTreeClassifier()

for i in range(15, 19):
    sfs = SequentialFeatureSelector(stablo, forward=False, k_features=i, verbose=0, scoring='accuracy', cv=5)
    sfs.fit(X_train, y_train)
    feat_names.append(list(sfs.k_feature_names_))

stablo.fit(X_train, y_train)
y_predict = stablo.predict(X_test)
sel = SelectFromModel(stablo)
print("Broj koriscenih parametara: ", len(sel.get_support()[sel.get_support()==True]))

print("Tacnost stabla je: ", accuracy_score(y_test, y_predict))
print("Preciznost stabla je: ", precision_score(y_test, y_predict))
print("Odziv stabla je: ", recall_score(y_test, y_predict))
print("F1 stabla je: ", f1_score(y_test, y_predict))
print(confusion_matrix(y_test, y_predict))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_predict)).plot()
plt.suptitle("Conf. Mat. Decision Tree Classifier")
print()

for i in range(len(feat_names)):
    feats = feat_names.pop(0)
    X_train1, X_test1, y_train1, y_test1 = train_test_split(X[feats], y, test_size=0.3, stratify=y)
    stablo.fit(X_train1, y_train1)
    y_predict = stablo.predict(X_test1)
    print("Tacnost stabla (za", len(feats), "param) je: ", accuracy_score(y_test1, y_predict))

print()
print()

'''plt.figure(figsize=(10, 10))
_ = tree.plot_tree(stablo,feature_names=dataset.columns.drop('satisfaction') , class_names='satisfaction',filled=True)
plt.show()
'''

'''Random Forest'''
randForest = RandomForestClassifier()
randForest.fit(X_train, y_train)
y_predict = randForest.predict(X_test)
sel = SelectFromModel(randForest)

print("Tacnost randForest je: ", accuracy_score(y_test, y_predict))
print("Preciznost randForest je: ", precision_score(y_test, y_predict))
print("Odziv randForest je: ", recall_score(y_test, y_predict))
print("F1 randForest je: ", f1_score(y_test, y_predict))
print(confusion_matrix(y_test, y_predict))

ConfusionMatrixDisplay(confusion_matrix(y_test, y_predict)).plot()
plt.suptitle("Conf. Mat. Random Forest Classifier")
plt.show()

print("Broj koriscenih parametara: ", len(sel.get_support()[sel.get_support()==True]))


'''PODESAVANJE HIPERPARAMETARA'''

'''Parametri za Decision Tree'''
'''
hyperparams = [
    {
        'criterion': ['gini', 'entropy'],
        'splitter': ['best', 'random'],
        'ccp_alpha': [0.0, 0.1, 0.5]

    }
]
grid = GridSearchCV(stablo, hyperparams, cv=10)
grid.fit(X_train, y_train)
print("najbolja kombinacija je: ", grid.best_params_)

stablo.criterion = grid.best_params_['criterion']
stablo.ccp_alpha = grid.best_params_['ccp_alpha']

stablo.fit(X_train, y_train)
y_predict = stablo.predict(X_test)
print("Tacnost stabla (posle podesavanja) je: ", accuracy_score(y_test, y_predict))
'''

'''Parametri za Random Forest'''
hyperparams = [
    {
        'n_estimators': [100, 300, 700],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
]
grid = GridSearchCV(randForest, hyperparams, cv=10, scoring='accuracy')
grid.fit(X_train, y_train)
print("najbolja kombinacija je: ", grid.best_params_)

randForest.n_estimators = grid.best_params_['n_estimators']
randForest.max_depth = grid.best_params_['max_depth']
randForest.min_samples_split = grid.best_params_['min_samples_split']
randForest.min_samples_leaf = grid.best_params_['min_samples_leaf']

randForest.fit(X_train, y_train)
y_predict = randForest.predict(X_test)
print("Tacnost randForest (posle podesavanja) je: ", accuracy_score(y_test, y_predict))
