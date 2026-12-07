import numpy as np
import pandas as pd
import requests
import torch

file = open("log.txt", "a")
ignoreList = []
def getValueFromContent(content,value,booleonValue):
    if booleonValue:
        return str(content.split(f"'{value}': ")[1].split(",")[0])
    else:
        return str(content.split(f"'{value}': '")[1].split("'")[0])

def groupStats(values, keys):
    uniqueKeys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    nGroups = len(uniqueKeys)
    counts = torch.bincount(inverse, minlength=nGroups).float()
    sums = torch.zeros(nGroups).scatter_add_(0, inverse, values)
    sqSums = torch.zeros(nGroups).scatter_add_(0, inverse, values ** 2)
    means = sums / counts

    variance = (sqSums - counts * means ** 2) / (counts - 1).clamp(min=1)
    variance = variance.clamp(min=0)
    std = torch.sqrt(variance)
    std = torch.where(counts > 1, std, torch.full_like(std, float("nan")))

    stdError = std / torch.sqrt(counts)
    margin = 1.96 * stdError

    return uniqueKeys, counts, means, margin

shortsIDs, moviesIDs = [],[]
urls = [["https://title-basics.netlify.app/page-pagenum.json",50],["https://title-ratings.netlify.app/page-pagenum.json",32]]
for url in urls:
    records = []
    shortsData, moviesData = [],[]
    for page in range(1, url[1] + 1):
        print(f"Page {str(page)}/{str(url[1])} processed")
        response = requests.get(url[0].replace("pagenum",str(page)), timeout=30)
        response.raise_for_status()
        for content in response.json():
            stringContent = str(content)
            file.write(str(content) + "\n")
            currentID = getValueFromContent(stringContent,"tconst", False)
            if urls.index(url) == 0:
                currentAdult = getValueFromContent(stringContent,"isAdult",True)
                currentTitle = getValueFromContent(stringContent,"titleType",False)
                file.write("titletype " + str(currentTitle) + "\n\n")
                if currentAdult==str(0):
                    if currentTitle == "short":
                        shortsData+=[content]
                        shortsIDs+=[currentID]
                    elif currentTitle == "movie":
                        moviesData+=[content]
                        moviesIDs+=[currentID]
                else:
                    ignoreList+=[currentID]
            else:
                currentNumVotes = int(getValueFromContent(stringContent,"numVotes",False))
                file.write(f"numvotes: {str(currentNumVotes)} id: {str(currentID)}\n\n\n")
                if currentNumVotes > 50 and content not in ignoreList:
                    # moviesData+=[content]
                    if currentID in shortsIDs:
                        shortsData+=[content]
                    # moviesData+=[content]
                    if currentID in moviesIDs:
                        moviesData+=[content]
            # records.extend(response.json())
        file.write(str(records))
    if urls.index(url) == 1:
        shortsRatings = pd.DataFrame(shortsData)
        moviesRatings = pd.DataFrame(moviesData)
    else:
        shortsBasics = pd.DataFrame(shortsData)
        moviesBasics = pd.DataFrame(moviesData)



moviesMerged = moviesBasics.merge(moviesRatings, on="tconst", how="inner")
shortsMerged = shortsBasics.merge(shortsRatings, on="tconst", how="inner")

shortsDF = shortsMerged.copy()
moviesDF = moviesMerged.copy()
titleTypes = [shortsDF,moviesDF]
counter = 0
for dfType in titleTypes:
    counter+=1
    dfType["startYear"] = pd.to_numeric(dfType["startYear"], errors="coerce")
    dfType["averageRating"] = pd.to_numeric(dfType["averageRating"], errors="coerce")
    dfType["numVotes"] = pd.to_numeric(dfType["numVotes"], errors="coerce").fillna(0)
    dfType = dfType.dropna(subset=["startYear", "averageRating"])
    dfType["startYear"] = dfType["startYear"].astype(int)
    tensorYears = torch.tensor(dfType["startYear"].values, dtype=torch.long)
    tensorRating = torch.tensor(dfType["averageRating"].values, dtype=torch.float32)
    tensorVotes = torch.tensor(dfType["numVotes"].values, dtype=torch.float32)

    decades = tensorYears // 10 * 10
    decadeKeys, decadeCounts, decadeMeans, decadeMargin = groupStats(tensorRating, decades)

    yearKeys, yearCounts, yearMeans, yearMargin = groupStats(tensorRating, tensorYears)
    _, yearVotesSum, _, _ = groupStats(tensorVotes, tensorYears)

    yearDecades = yearKeys // 10 * 10
    idx = torch.searchsorted(decadeKeys, yearDecades)
    decadeMeanForYear = decadeMeans[idx]
    diff = yearMeans - decadeMeanForYear

    significant = diff.abs() > yearMargin

    reliable = (yearCounts >= 100) & (yearMargin <= 0.25)
    if counter==1:
        shortYearKeys = yearKeys
        shortReliable = reliable
        shortDecadeSummary = pd.DataFrame({
            "decade": decadeKeys.numpy(),
            "films": decadeCounts.numpy().astype(int),
            "decadeAvgRating": decadeMeans.numpy().round(3),
            "marginOfError": decadeMargin.numpy().round(3),
        })

        yearLabels = np.where(diff.numpy() > 0, "higher",
                    np.where(diff.numpy() < 0, "lower", "equal"))

        shortYearSummary = pd.DataFrame({
            "year": yearKeys.numpy(),
            "decade": yearDecades.numpy(),
            "films": yearCounts.numpy().astype(int),
            "totalVotes": yearVotesSum.numpy().astype(int),
            "yearAvgRating": yearMeans.numpy().round(3),
            "marginOfError": yearMargin.numpy().round(3),
            "decadeAvgRating": decadeMeanForYear.numpy().round(3),
            "vsDecade": yearLabels,
            "differenceIsSignificant": significant.numpy(),
            "reliability": np.where(reliable.numpy(), "reliable", "low"),
        })
    else:
        movieYearKeys = yearKeys
        movieReliable = reliable
        movieDecadeSummary = pd.DataFrame({
            "decade": decadeKeys.numpy(),
            "films": decadeCounts.numpy().astype(int),
            "decadeAvgRating": decadeMeans.numpy().round(3),
            "marginOfError": decadeMargin.numpy().round(3),
        })

        yearLabels = np.where(diff.numpy() > 0, "higher",
                    np.where(diff.numpy() < 0, "lower", "equal"))

        movieYearSummary = pd.DataFrame({
            "year": yearKeys.numpy(),
            "decade": yearDecades.numpy(),
            "films": yearCounts.numpy().astype(int),
            "totalVotes": yearVotesSum.numpy().astype(int),
            "yearAvgRating": yearMeans.numpy().round(3),
            "marginOfError": yearMargin.numpy().round(3),
            "decadeAvgRating": decadeMeanForYear.numpy().round(3),
            "vsDecade": yearLabels,
            "differenceIsSignificant": significant.numpy(),
            "reliability": np.where(reliable.numpy(), "reliable", "low"),
        })


print(str(len(shortsDF)))
print(str(len(moviesDF)))

print("Average rating per decade for short films:")
print(shortDecadeSummary.to_string(index=False))
print("\nYearly averages compared with their decade:")
print(shortYearSummary.to_string(index=False))
print("\nSummary of reliability:")
print(f"{int(shortReliable.sum())} of {len(shortYearKeys)} years are reliable (more than 50 films)")


print("Average rating per decade for movies:")
print(movieDecadeSummary.to_string(index=False))
print("\nYearly averages compared with their decade:")
print(movieYearSummary.to_string(index=False))
print("\nSummary of reliability:")
print(f"{int(movieReliable.sum())} of {len(movieYearKeys)} years are reliable (more than 50 films)")