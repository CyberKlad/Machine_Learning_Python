#Korbin Gillette Project4 Python CS437 Pokemon Clustering
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.base import TransformerMixin, BaseEstimator 
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler

def main():
    #open and store csv
    data = pd.read_csv('Pokemon.csv');
    #replace NaN with zeros
    for head in data.columns:
        data[head] = data[head].fillna(0)
    #remove columns not used
    data = data.drop( columns = ['#','Total','Type 2','Generation','Legendary',] )

    #create pipline 
    steps = [
            ( 'scale', MinMaxScaler() ),
            ( 'cluster', KMeans(2) ),
            ]
    pipe = Pipeline(steps)

    typelist = pd.unique(data['Type 1'])
    clustlist = []
    #my loop for otimizing clusters
    for type1 in typelist:
        #create a dataframe for each of the type 1's
        rows = np.where(data[ 'Type 1' ] == type1 )
        typedata = data.loc[rows]
        typedata = typedata.drop( columns = ['Type 1'] )
        #remove the name for clustering
        typedata_stats = typedata.drop( columns = ['Name'] )
        bestclust = 2
        bestsilho = 0
        print(type1+'\n-----------')
        #check clusters 2-14
        for n_clusters in range(2,15):
            if (typedata_stats.shape[0] == n_clusters):
                break
            pipe.set_params( cluster__n_clusters = n_clusters )
            pipe.fit(typedata_stats)
            predict = pipe.predict(typedata_stats)
            score = silhouette_score(typedata_stats,predict)
            print(str(n_clusters)+' clusters: '+str(score))
            #save the best cluster
            if (score > bestsilho):
                bestsilho = score
                bestclust = n_clusters
        print('best number of clusters: '+str(bestclust))
        clustlist.append(bestclust)
        print('best score: '+str(bestsilho))
        print()
    print()

    #print out the clusters and the centroid value
    curs = 0
    for type1 in typelist:
        rows = np.where(data[ 'Type 1' ] == type1 )
        typedata = data.loc[rows]
        typedata = typedata.drop( columns = ['Type 1'] )
        typedata_stats = typedata.drop( columns = ['Name'] )
        pipe.set_params( cluster__n_clusters = clustlist[curs] )
        pipe.fit(typedata_stats)
        predict = pipe.predict(typedata_stats)
        #place the prediction into the dataframe to help break the dataframe
        typedata['cluster'] = predict
        print(type1+'\n-----')
        for n_cluster in range(clustlist[curs]):
            #put each cluster into its own dataframe for printing
            clustrows = np.where(typedata[ 'cluster' ] == n_cluster )
            printdata = typedata.iloc[clustrows]
            printdata = printdata.drop( columns = ['cluster'] )
            print('Cluster '+str(n_cluster))
            print(printdata)
            #find the centroid
            print('Mean HP: '+str(printdata.loc[:, 'HP'].mean()))
            print('Mean Attack: '+str(printdata.loc[:, 'Attack'].mean()))
            print('Mean Defense: '+str(printdata.loc[:, 'Defense'].mean()))
            print('Mean Sp. Atk: '+str(printdata.loc[:, 'Sp. Atk'].mean()))
            print('Mean Sp. Def: '+str(printdata.loc[:, 'Sp. Def'].mean()))
            print('Mean Speed: '+str(printdata.loc[:, 'Speed'].mean()))
            print()
        curs += 1

if __name__ == '__main__':
    main();
