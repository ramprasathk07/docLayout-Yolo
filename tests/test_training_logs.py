import json

from scripts.check_training_logs import inspect_run, main


def test_running_csv_is_read_without_its_incomplete_last_append(tmp_path):
    (tmp_path / "results.csv").write_text(
        "epoch, train/box_om_loss, metrics/mAP50(B), val/cls_oo_loss\n"
        "1, 1.945, 0.295, 2.1\n2, 1.2"
    )
    report = inspect_run(tmp_path)
    assert report["completed_csv_epochs"] == 1
    assert report["csv_metrics"]["metrics/mAP50(B)"] == 0.295
    assert "callback reports are missing" in report["callback_status"]


def test_local_callback_evidence_and_exact_run_link_are_reported(tmp_path):
    epochs = tmp_path / "reports/epochs"
    epochs.mkdir(parents=True)
    (epochs / "0001.json").write_text(
        json.dumps(
            {
                "epoch": 1,
                "train/box_om_loss": 1.945,
                "val/metrics/mAP50(B)": 0.295,
                "WANDB_API_KEY": "must-not-be-printed",
            }
        )
    )
    (tmp_path / "wandb_run.json").write_text(
        json.dumps(
            {
                "id": "current-run",
                "entity": "New_103",
                "project": "indicdlp-doclayout",
                "mode": "online",
            }
        )
    )
    report = inspect_run(tmp_path)
    assert report["reported_epoch"] == 1 and report["epoch_report_count"] == 1
    assert report["reported_metrics"]["val/metrics/mAP50(B)"] == 0.295
    assert report["wandb_run_url"].endswith(
        "/New_103/indicdlp-doclayout/runs/current-run"
    )
    assert "must-not-be-printed" not in json.dumps(report)


def test_failed_startup_folder_is_distinguished_from_epoch_logs(tmp_path, capsys):
    failed = tmp_path / "old-startup"
    failed.mkdir()
    (failed / "wandb_run.json").write_text('{"id":"old-run","mode":"online"}')
    main(["--root", str(tmp_path)])
    report = json.loads(capsys.readouterr().out)[0]
    assert report["completed_csv_epochs"] == 0 and report["epoch_report_count"] == 0
    assert "No completed epoch" in report["callback_status"]
