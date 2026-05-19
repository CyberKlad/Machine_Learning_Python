#Korbin Gillette Project1 Python CS437 Naive Bayes Classifier
import pandas as pd;
import numpy as np;
import math;
import sys;

def main():
    #enum for class_type
    MAMMAL = 0;
    BIRD = 1;
    REPTILE = 2;
    FISH = 3;
    AMPHIBIAN = 4;
    BUG = 5;
    INVERTEBRATE = 6;

    #open and store csv
    data = pd.read_csv('zoo.csv');

    #create seperate columns for legs
    data['zeroleg'] = data['legs'];
    data['twoleg'] = data['legs'];
    data['fourleg'] = data['legs'];
    data['fiveleg'] = data['legs'];
    data['sixleg'] = data['legs'];
    data['eightleg'] = data['legs'];

    #place class_type back onto the end
    move = data.pop('class_type');
    data.insert(len(data.columns), 'class_type', move);

    #change each new column to a bool input
    for cel in range(len(data.index)):
        if (data.at[cel,'legs'] == 0):
            data.at[cel,'zeroleg'] = 1;
            data.at[cel,'twoleg'] = 0;
            data.at[cel,'fourleg'] = 0;
            data.at[cel,'fiveleg'] = 0;
            data.at[cel,'sixleg'] = 0;
            data.at[cel,'eightleg'] = 0;
        elif (data.at[cel,'legs'] == 2):
            data.at[cel,'zeroleg'] = 0;
            data.at[cel,'twoleg'] = 1;
            data.at[cel,'fourleg'] = 0;
            data.at[cel,'fiveleg'] = 0;
            data.at[cel,'sixleg'] = 0;
            data.at[cel,'eightleg'] = 0;
        elif (data.at[cel,'legs'] == 4):
            data.at[cel,'zeroleg'] = 0;
            data.at[cel,'twoleg'] = 0;
            data.at[cel,'fourleg'] = 1;
            data.at[cel,'fiveleg'] = 0;
            data.at[cel,'sixleg'] = 0;
            data.at[cel,'eightleg'] = 0;
        elif (data.at[cel,'legs'] == 5):
            data.at[cel,'zeroleg'] = 0;
            data.at[cel,'twoleg'] = 0;
            data.at[cel,'fourleg'] = 0;
            data.at[cel,'fiveleg'] = 1;
            data.at[cel,'sixleg'] = 0;
            data.at[cel,'eightleg'] = 0;
        elif (data.at[cel,'legs'] == 6):
            data.at[cel,'zeroleg'] = 0;
            data.at[cel,'twoleg'] = 0;
            data.at[cel,'fourleg'] = 0;
            data.at[cel,'fiveleg'] = 0;
            data.at[cel,'sixleg'] = 1;
            data.at[cel,'eightleg'] = 0;
        elif (data.at[cel,'legs'] == 8):
            data.at[cel,'zeroleg'] = 0;
            data.at[cel,'twoleg'] = 0;
            data.at[cel,'fourleg'] = 0;
            data.at[cel,'fiveleg'] = 0;
            data.at[cel,'sixleg'] = 0;
            data.at[cel,'eightleg'] = 1;

    #remove the column I broke up into seperate bool columns
    data.pop('legs');

    #grab 70% for training
    train = data.sample( frac = 0.7 );

    #here we are declaring this machine will only work for 7 target options
    #and binary options for each feature except for legs we will treat as binary
    dmsn = 7;
    dmsnFEAT = 2;

    #alpha can be changes but needs to be a small number between 0 and 1
    alpha = 0.001;
    width = (len(train.columns)-2);

    #grab the rest of the data for testing (30%)
    test = data.drop( train.index );

    #add three columns for output
    test['predicted'] = data['class_type'];
    test['probability'] = data['class_type'];
    test['correct'] = data['class_type'];

    #initialize a lookup table with all zeros using numpy one for feature true one for false
    lutable = np.zeros((dmsn,width));
    nolutable = lutable.copy();

    #create an array of all of the features minus the name of the animal
    #and minus the target feature
    featArray = [];
    for head in train.columns:
        featArray.append(head);
    featArray.pop(0);
    featArray.pop(-1);

    #create starting propabilities
    baseProb = [0,0,0,0,0,0,0];
    baseProb[0] = ((len(train.query('class_type == 1').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[1] = ((len(train.query('class_type == 2').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[2] = ((len(train.query('class_type == 3').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[3] = ((len(train.query('class_type == 4').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[4] = ((len(train.query('class_type == 5').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[5] = ((len(train.query('class_type == 6').index))+alpha)/((len(train.index))+(alpha*dmsn));
    baseProb[6] = ((len(train.query('class_type == 7').index))+alpha)/((len(train.index))+(alpha*dmsn));

    for i in range(dmsn):
        baseProb[i] = math.log(baseProb[i],2);

    #define probability as a function for readablility in following loop
    def condit_prob (sheet, class_type, feature, value): 
        queryOne = 'class_type == ' + str(class_type+1);
        queryTwo = feature + ' == '+ str(value);
        classType = sheet.query(queryOne);
        feature = classType.query(queryTwo);

        numer = feature.shape[0];
        denum = classType.shape[0];

        return (numer+alpha)/(denum+(alpha*dmsnFEAT));

    #populate values in lookup table
    col = -1;
    for feat in featArray:
        col += 1;
        for animal in range(dmsn):
            lutable[animal][col] = condit_prob (train, animal, feat, 1);
            nolutable[animal][col] = condit_prob (train, animal, feat, 0);

    #run through test data creating probabilities with the provided data
    for index,row in test.iterrows():

        #of probability that its a certain animal which is the same for all
        pAnimal = baseProb.copy();
        
        for i in range (width):
            #check each feature if its true then add the log2 of feature given animal to each probability
            if (row.iloc[i+1] == 1):
                pAnimal[MAMMAL] = pAnimal[MAMMAL] + math.log(lutable[MAMMAL][i],2);
                pAnimal[BIRD] = pAnimal[BIRD] + math.log(lutable[BIRD][i],2);
                pAnimal[REPTILE] = pAnimal[REPTILE] + math.log(lutable[REPTILE][i],2);
                pAnimal[FISH] = pAnimal[FISH] + math.log(lutable[FISH][i],2);
                pAnimal[AMPHIBIAN] = pAnimal[AMPHIBIAN] + math.log(lutable[AMPHIBIAN][i],2);
                pAnimal[BUG] = pAnimal[BUG] + math.log(lutable[BUG][i],2);
                pAnimal[INVERTEBRATE] = pAnimal[INVERTEBRATE] + math.log(lutable[INVERTEBRATE][i],2);
            #check each feature if its false then add the log2 of not feature given animal to each probability
            if (row.iloc[i+1] == 0):
                pAnimal[MAMMAL] = pAnimal[MAMMAL] +  math.log(nolutable[MAMMAL][i],2);
                pAnimal[BIRD] = pAnimal[BIRD] +  math.log(nolutable[BIRD][i],2);
                pAnimal[REPTILE] = pAnimal[REPTILE] + math.log(nolutable[REPTILE][i],2);
                pAnimal[FISH] = pAnimal[FISH] + math.log(nolutable[FISH][i],2);
                pAnimal[AMPHIBIAN] = pAnimal[AMPHIBIAN] + math.log(nolutable[AMPHIBIAN][i],2);
                pAnimal[BUG] = pAnimal[BUG] + math.log(nolutable[BUG][i],2);
                pAnimal[INVERTEBRATE] = pAnimal[INVERTEBRATE] + math.log(nolutable[INVERTEBRATE][i],2);
                
        #reverse log during last step by taking 2 to the power of the result        
        pAnimal[MAMMAL] = math.pow(2,pAnimal[MAMMAL]);
        pAnimal[BIRD] = math.pow(2,pAnimal[BIRD]);
        pAnimal[REPTILE] = math.pow(2,pAnimal[REPTILE]);
        pAnimal[FISH] = math.pow(2,pAnimal[FISH]);
        pAnimal[AMPHIBIAN] = math.pow(2,pAnimal[AMPHIBIAN]);
        pAnimal[BUG] = math.pow(2,pAnimal[BUG]);
        pAnimal[INVERTEBRATE] = math.pow(2,pAnimal[INVERTEBRATE]);

        ratDenum = pAnimal[MAMMAL]+pAnimal[BIRD]+pAnimal[REPTILE]+pAnimal[FISH]+pAnimal[AMPHIBIAN]+pAnimal[BUG]+pAnimal[INVERTEBRATE];
        #change ratios to percents
        pAnimal[MAMMAL] = pAnimal[MAMMAL]/ratDenum;
        pAnimal[BIRD] = pAnimal[BIRD]/ratDenum
        pAnimal[REPTILE] = pAnimal[REPTILE]/ratDenum;
        pAnimal[FISH] = pAnimal[FISH]/ratDenum;
        pAnimal[AMPHIBIAN] = pAnimal[AMPHIBIAN]/ratDenum;
        pAnimal[BUG] = pAnimal[BUG]/ratDenum;
        pAnimal[INVERTEBRATE] = pAnimal[INVERTEBRATE]/ratDenum;

        #loop through and find the largest percent
        maxP = 0;
        maxI = 0;
        for j in range(dmsn):
            if (pAnimal[j] > maxP):
                maxP = pAnimal[j];
                maxI = j+1;
        test.at[index,'predicted'] = maxI;
        test.at[index,'probability'] = maxP;
        if (test.at[index,'predicted'] == test['class_type'][index]):
            test.at[index,'correct'] = 'CORRECT';
        else:
            test.at[index,'correct'] = 'wrong';

    test.to_csv(sys.stdout, index=False);

if __name__=="__main__":
    main();
