"""
Dataset Detective
Assignment Date: 24-02-2026
Description: Load a dataset, display top rows, find highest value column,
count missing values, share 5 insights.
"""

import pandas as pd
import numpy as np


def create_sample_dataset():
    """Create a sample dataset for analysis."""
    np.random.seed(42)
    n = 100

    data = {
        "Student_ID": range(1, n + 1),
        "Name": [f"Student_{i}" for i in range(1, n + 1)],
        "Age": np.random.randint(18, 30, size=n),
        "Gender": np.random.choice(["Male", "Female", "Other"], size=n, p=[0.45, 0.45, 0.10]),
        "Math_Score": np.random.randint(30, 100, size=n).astype(float),
        "Science_Score": np.random.randint(25, 100, size=n).astype(float),
        "English_Score": np.random.randint(40, 100, size=n).astype(float),
        "Attendance_%": np.random.uniform(50, 100, size=n).round(1),
        "Study_Hours_Per_Week": np.random.randint(2, 40, size=n).astype(float),
        "Part_Time_Job": np.random.choice(["Yes", "No"], size=n, p=[0.3, 0.7]),
    }

    df = pd.DataFrame(data)

    # Introduce some missing values
    missing_indices = np.random.choice(n, size=8, replace=False)
    df.loc[missing_indices[:3], "Math_Score"] = np.nan
    df.loc[missing_indices[3:5], "Science_Score"] = np.nan
    df.loc[missing_indices[5:7], "Study_Hours_Per_Week"] = np.nan
    df.loc[missing_indices[7], "Attendance_%"] = np.nan

    return df


def load_dataset():
    """Load dataset - creates sample if no CSV file exists."""
    try:
        df = pd.read_csv("student_data.csv")
        print("   ✅ Loaded 'student_data.csv' successfully!")
    except FileNotFoundError:
        print("   ⚠️ No CSV file found. Creating sample dataset...")
        df = create_sample_dataset()
        df.to_csv("student_data.csv", index=False)
        print("   ✅ Sample dataset created and saved as 'student_data.csv'!")
    return df


def display_top_rows(df, n=10):
    """Display top N rows of the dataset."""
    print(f"\n{'=' * 65}")
    print(f"   📋 TOP {n} ROWS OF THE DATASET")
    print(f"{'=' * 65}")
    print(df.head(n).to_string(index=False))


def dataset_overview(df):
    """Display basic overview of the dataset."""
    print(f"\n{'=' * 65}")
    print(f"   📊 DATASET OVERVIEW")
    print(f"{'=' * 65}")
    print(f"   Rows    : {df.shape[0]}")
    print(f"   Columns : {df.shape[1]}")
    print(f"\n   Column Names & Types:")
    for col in df.columns:
        print(f"     • {col:<25} → {df[col].dtype}")


def find_highest_value_column(df):
    """Find the column with the highest average value (numeric only)."""
    print(f"\n{'=' * 65}")
    print(f"   🏆 HIGHEST VALUE COLUMN (by average)")
    print(f"{'=' * 65}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    averages = {}

    for col in numeric_cols:
        avg = df[col].mean()
        averages[col] = avg
        print(f"   {col:<25} → Average: {avg:.2f}")

    highest_col = max(averages, key=averages.get)
    print(f"\n   🥇 Highest Average Column: '{highest_col}' with avg = {averages[highest_col]:.2f}")


def count_missing_values(df):
    """Count and display missing values per column."""
    print(f"\n{'=' * 65}")
    print(f"   ❓ MISSING VALUES ANALYSIS")
    print(f"{'=' * 65}")

    missing = df.isnull().sum()
    total_missing = missing.sum()

    for col in df.columns:
        count = missing[col]
        pct = (count / len(df)) * 100
        status = "✅" if count == 0 else "⚠️"
        print(f"   {status} {col:<25} → {count:>3} missing ({pct:.1f}%)")

    print(f"\n   📊 Total Missing Values: {total_missing}")
    print(f"   📊 Total Cells: {df.shape[0] * df.shape[1]}")
    print(f"   📊 Missing Percentage: {(total_missing / (df.shape[0] * df.shape[1])) * 100:.2f}%")


def share_insights(df):
    """Share 5 insights from the dataset."""
    print(f"\n{'=' * 65}")
    print(f"   💡 5 KEY INSIGHTS")
    print(f"{'=' * 65}")

    # Insight 1: Best performing subject
    score_cols = ["Math_Score", "Science_Score", "English_Score"]
    avg_scores = {col: df[col].mean() for col in score_cols}
    best_subject = max(avg_scores, key=avg_scores.get)
    print(f"""
   1️⃣ BEST PERFORMING SUBJECT
      {best_subject.replace('_', ' ')} has the highest average score
      of {avg_scores[best_subject]:.1f}, suggesting students perform
      best in this subject overall.
    """)

    # Insight 2: Study hours impact
    median_hours = df["Study_Hours_Per_Week"].median()
    high_study = df[df["Study_Hours_Per_Week"] >= median_hours]
    low_study = df[df["Study_Hours_Per_Week"] < median_hours]
    high_avg = high_study[score_cols].mean().mean()
    low_avg = low_study[score_cols].mean().mean()
    print(f"""   2️⃣ STUDY HOURS IMPACT
      Students studying ≥{median_hours:.0f} hrs/week score an average of
      {high_avg:.1f}, while those studying less score {low_avg:.1f}.
      Difference: {abs(high_avg - low_avg):.1f} points.
    """)

    # Insight 3: Attendance correlation
    high_att = df[df["Attendance_%"] >= 80]
    low_att = df[df["Attendance_%"] < 80]
    print(f"""   3️⃣ ATTENDANCE MATTERS
      Students with ≥80% attendance: avg score = {high_att[score_cols].mean().mean():.1f}
      Students with <80% attendance: avg score = {low_att[score_cols].mean().mean():.1f}
      Higher attendance correlates with better performance.
    """)

    # Insight 4: Gender distribution
    gender_counts = df["Gender"].value_counts()
    print(f"""   4️⃣ GENDER DISTRIBUTION
      {', '.join([f'{g}: {c} ({c/len(df)*100:.0f}%)' for g, c in gender_counts.items()])}
      The dataset has a fairly balanced gender distribution.
    """)

    # Insight 5: Part-time job impact
    job_yes = df[df["Part_Time_Job"] == "Yes"]
    job_no = df[df["Part_Time_Job"] == "No"]
    print(f"""   5️⃣ PART-TIME JOB IMPACT
      Students with a part-time job: avg score = {job_yes[score_cols].mean().mean():.1f}
      Students without a part-time job: avg score = {job_no[score_cols].mean().mean():.1f}
      Part-time employment {'slightly lowers' if job_yes[score_cols].mean().mean() < job_no[score_cols].mean().mean() else 'does not lower'} academic performance.
    """)


def main():
    print("=" * 65)
    print("       🔍  DATASET DETECTIVE  🔍")
    print("=" * 65)

    # Step 1: Load Dataset
    df = load_dataset()

    # Step 2: Overview
    dataset_overview(df)

    # Step 3: Display Top Rows
    display_top_rows(df)

    # Step 4: Find Highest Value Column
    find_highest_value_column(df)

    # Step 5: Count Missing Values
    count_missing_values(df)

    # Step 6: Share 5 Insights
    share_insights(df)

    print(f"\n{'=' * 65}")
    print("   ✅ Dataset Detective analysis complete!")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
