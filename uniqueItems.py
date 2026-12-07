import numpy as np
import pandas as pd
import requests
import torch


minVotesReliable = 100 
maxMarginReliable = 0.25   

file = open("log.txt", "a")
ignoreList = []
def getValueFromContent(content,value,booleonValue):
    if booleonValue:
        return str(string_content.split(f"'{value}': ")[1].split(",")[0])
    else:
        return str(string_content.split(f"'{value}': '")[1].split("'")[0])

urls = [["https://title-basics.netlify.app/page-pagenum.json",35],["https://title-ratings.netlify.app/page-pagenum.json",0]]
allCombinations = []
for url in urls:
    shortsData, moviesData = [],[]
    for page in range(1, url[1] + 1):
        print(str(page))
        response = requests.get(url[0].replace("pagenum",str(page)), timeout=30)
        response.raise_for_status()
        for content in response.json():
            string_content = str(content)
            if urls.index(url) == 0:
                currentTitle = getValueFromContent(content,"titleType",False)
                if currentTitle not in allCombinations:
                    allCombinations+=[[currentTitle,0]]
                counter = -1
                for item in allCombinations:
                    counter+=1
                    if item[0] == currentTitle:
                        allCombinations[counter][1]+=1
print(str(allCombinations))