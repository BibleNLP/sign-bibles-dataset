# Rank Segments In a Video Task

## Description
Given segments in a video and a verse, rank the segments according to relevance.

Inputs: 
* The text of a verse
* segment indices in a video as well as their start and end frames 

Example Input: "It is a silly place" has two segments in the video which are 'relevant' and should be retrieved.
```
seg_idx,query_text,video_id,start_frame,end_frame,total_frames
0,It is a silly place.,video_01,0,100,10000
1,The Castle Aaargh!,video_01,100,200,10000
2,It is a silly place.,video_01,300,400,10000
3,This is an ex-parrot!,video_01,400,500,10000
````
Output:
* rank every segment for every query; rank 0 is the most relevant, and ranks within a query should be distinct

Example correct predictions for query "It is a silly place":
```
video_id,query_text,rank,seg_idx
video_01,It is a silly place.,0,0 # segment 0 ranked first, good!
video_01,It is a silly place.,1,2 # segment 2 ranked second, great!
video_01,It is a silly place.,2,1 # Not relevant for this query, placed below the others
video_01,It is a silly place.,3,3 # Also not relevant for this query, placed below the others
```

A query is a `(video_id, query_text)` pair: `seg_idx` restarts at 0 in every video, so both
columns are required in the ground truth and in the predictions.

## Evaluation
Metrics (precision@k, recall@k, MRR, MAP, NDCG) are averaged over every query in the ground
truth. A query with no predictions scores 0, and recall counts relevant segments that were
never predicted. The metrics are computed by `trec_eval` (through `pytrec_eval`): `P_k`,
`recall_k`, `recip_rank`, `map` and `ndcg`, averaged as `trec_eval -c` does, so the numbers
are comparable with other retrieval benchmarks. Put results in a CSV and use

```
python sign_bibles_dataset/tasks/text2video/extract_ground_truth_from_webdataset.py --language-subset ase
python sign_bibles_dataset/tasks/text2video/rank_segments_in_video/evaluate_predictions.py path/to/ground_truth.csv sign-bibles-dataset/sign_bibles_dataset/tasks/text2video/rank_segments_in_video/example_predictions/wrong_predictions.csv 
```