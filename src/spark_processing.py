
import os
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    count,
    countDistinct,
    avg,
    sum as spark_sum,
    round as spark_round
)


def run_spark_processing():

    base_dir = Path(__file__).resolve().parent.parent
    input_path = base_dir / "data" / "processed" / "cleaned_viewing_events.csv"
    output_dir = base_dir / "outputs"

    output_dir.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("MediaPulse Audience Analytics")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    try:
        print("Loading cleaned viewing data...")

        df = (
            spark.read
            .option("header", True)
            .option("inferSchema", True)
            .option("multiLine", True)
            .option("quote", '"')
            .option("escape", '"')
            .csv(str(input_path))
        )

        print("Total records:", df.count())

        print("\nRegion-wise Analytics:")

        region_summary = (
            df.groupBy("region")
            .agg(
                count("*").alias("total_views"),
                countDistinct("viewer_id").alias("unique_viewers"),
                spark_round(avg("watch_duration_minutes"), 2)
                .alias("avg_watch_duration"),
                spark_round(avg("completion_rate") * 100, 2)
                .alias("avg_completion_percentage")
            )
            .orderBy("total_views", ascending=False)
        )

        region_summary.show(truncate=False)

        region_summary.toPandas().to_csv(
            output_dir / "spark_region_summary.csv",
            index=False
        )

        print("\nGenre-wise Analytics:")

        genre_summary = (
            df.groupBy("genre")
            .agg(
                count("*").alias("total_views"),
                countDistinct("viewer_id").alias("unique_viewers"),
                spark_round(
                    spark_sum("watch_duration_minutes"), 2
                ).alias("total_watch_minutes")
            )
            .orderBy("total_views", ascending=False)
        )

        genre_summary.show(10, truncate=False)

        genre_summary.toPandas().to_csv(
            output_dir / "spark_genre_summary.csv",
            index=False
        )

        print("\nDevice-wise Analytics:")

        device_summary = (
            df.groupBy("device")
            .agg(
                count("*").alias("total_views"),
                countDistinct("viewer_id").alias("unique_viewers"),
                spark_round(avg("completion_rate") * 100, 2)
                .alias("avg_completion_percentage")
            )
            .orderBy("total_views", ascending=False)
        )

        device_summary.show(truncate=False)

        device_summary.toPandas().to_csv(
            output_dir / "spark_device_summary.csv",
            index=False
        )

        print("\nPySpark processing completed!")
        print("Outputs saved in:", output_dir)

    finally:
        spark.stop()


if __name__ == "__main__":
    run_spark_processing()
