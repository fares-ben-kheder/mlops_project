from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_code, flow_evaluate, flow_train

TZ = "Africa/Lagos"

if __name__ == "__main__":
    code_dep = flow_code.to_deployment(
        name="ml-pipeline-code",
        schedules=[CronSchedule(cron="30 1 * * *", timezone=TZ)],
        tags=["mlops", "code"],
    )
    all_dep = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone=TZ)],
        tags=["mlops", "full-pipeline"],
    )
    train_dep = flow_train.to_deployment(
        name="ml-pipeline-train",
        schedules=[CronSchedule(cron="0 3 * * *", timezone=TZ)],
        tags=["mlops", "train"],
    )
    evaluate_dep = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        schedules=[CronSchedule(cron="0 4 * * *", timezone=TZ)],
        tags=["mlops", "evaluate"],
    )
    serve(code_dep, all_dep, train_dep, evaluate_dep)
