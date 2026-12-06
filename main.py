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

urls = [["https://title-ratings.netlify.app/page-pagenum.json",1],["https://title-basics.netlify.app/page-pagenum.json",1]]
for url in urls:
    records = []
    for page in range(1, url[1] + 1):
        print(str(page))
        response = requests.get(url[0].replace("pagenum",str(page)), timeout=30)
        response.raise_for_status()
        for content in response.json():
            string_content = str(content)
            file.write(str(content) + "\n")
            currentID = getValueFromContent(content,"tconst", False)
            if urls.index(url) == 0:
                currentNumVotes = int(getValueFromContent(content,"numVotes",False))
                file.write(f"numvotes: {str(currentNumVotes)} id: {str(currentID)}\n\n\n")
                if currentNumVotes < 50:
                    ignoreList+=[currentID]
                    file.write("\nignoring bc less than 50 votes\n\n\n\n")
                else:
                    records+=[content]
            else:
                print(str(content))
                currentAdult = getValueFromContent(content,"isAdult",True)
                if currentID not in ignoreList and currentAdult!=str(1):
                    records+=[content]
            # records.extend(response.json())
        file.write(str(records))
    if urls.index(url) == 1:
        ratings = pd.DataFrame(records)
    else:
        basics = pd.DataFrame(records)


merged = basics.merge(ratings, on="tconst", how="inner")

df = merged.copy()
df["startYear"] = pd.to_numeric(df["startYear"], errors="coerce")
df["averageRating"] = pd.to_numeric(df["averageRating"], errors="coerce")
df["numVotes"] = pd.to_numeric(df["numVotes"], errors="coerce").fillna(0)
df = df.dropna(subset=["startYear", "averageRating"])
df["startYear"] = df["startYear"].astype(int)

# print(f"Basics titles loaded: {basics_count}")
# print(f"Titles matched to ratings: {len(merged)}")
# print(f"Titles used after cleaning: {len(df)}\n")

tensorYears = torch.tensor(df["startYear"].values, dtype=torch.long)
tensorRating = torch.tensor(df["averageRating"].values, dtype=torch.float32)
tensorVotes = torch.tensor(df["numVotes"].values, dtype=torch.float32)


def group_stats(values, keys):
    unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    n_groups = len(unique_keys)
    counts = torch.bincount(inverse, minlength=n_groups).float()
    sums = torch.zeros(n_groups).scatter_add_(0, inverse, values)
    sq_sums = torch.zeros(n_groups).scatter_add_(0, inverse, values ** 2)
    means = sums / counts

    variance = (sq_sums - counts * means ** 2) / (counts - 1).clamp(min=1)
    variance = variance.clamp(min=0)
    std = torch.sqrt(variance)
    std = torch.where(counts > 1, std, torch.full_like(std, float("nan")))

    std_error = std / torch.sqrt(counts)
    margin = 1.96 * std_error 

    return unique_keys, counts, means, margin

decades = tensorYears // 10 * 10
decade_keys, decade_counts, decade_means, decade_margin = group_stats(tensorRating, decades)

year_keys, year_counts, year_means, year_margin = group_stats(tensorRating, tensorYears)
_, year_votes_sum, _, _ = group_stats(tensorVotes, tensorYears)

year_decades = year_keys // 10 * 10
idx = torch.searchsorted(decade_keys, year_decades)
decade_mean_for_year = decade_means[idx]
diff = year_means - decade_mean_for_year

significant = diff.abs() > year_margin

reliable = (year_counts >= minVotesReliable) & (year_margin <= maxMarginReliable)

decade_summary = pd.DataFrame({
    "decade": decade_keys.numpy(),
    "films": decade_counts.numpy().astype(int),
    "decade_avg_rating": decade_means.numpy().round(3),
    "margin_of_error": decade_margin.numpy().round(3),
})

year_labels = np.where(diff.numpy() > 0, "higher",
              np.where(diff.numpy() < 0, "lower", "equal"))

year_summary = pd.DataFrame({
    "year": year_keys.numpy(),
    "decade": year_decades.numpy(),
    "films": year_counts.numpy().astype(int),
    "total_votes": year_votes_sum.numpy().astype(int),
    "year_avg_rating": year_means.numpy().round(3),
    "margin_of_error": year_margin.numpy().round(3),
    "decade_avg_rating": decade_mean_for_year.numpy().round(3),
    "vs_decade": year_labels,
    "difference_is_significant": significant.numpy(),
    "reliability": np.where(reliable.numpy(), "reliable", "low"),
})

print("Average rating per decade:")
print(decade_summary.to_string(index=False))
print("\nYearly averages compared with their decade:")
print(year_summary.to_string(index=False))

print("\nSummary of reliability:")
print(f"Years marked reliable: {int(reliable.sum())} of {len(year_keys)}")
# print(f"Years with significant differences from their decade: {int(significant.sum())} of {len(year_keys)}")
print(str(len(ignoreList)))
# print(f"Titles used after cleaning: {len(df)}\n")
