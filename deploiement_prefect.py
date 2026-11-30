from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_train

if __name__ == "__main__":
    all_dep = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Lagos")],
        tags=["mlops", "full-pipeline"],
    )
    train_dep = flow_train.to_deployment(
        name="ml-pipeline-train",
        schedules=[CronSchedule(cron="0 3 * * *", timezone="Africa/Lagos")],
        tags=["mlops", "train"],
    )
    serve(all_dep, train_dep)
