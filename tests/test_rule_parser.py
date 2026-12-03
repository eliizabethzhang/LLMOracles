from polymarket_oracle.rule_parser import ResolutionSpecification


def test_resolution_specification_shape():
    value = ResolutionSpecification(
        event="Team A vs Team B match",
        resolution_condition="Select the team that wins the completed match.",
        outcomes=["Team A", "Team B"],
        threshold=None,
        start_time=None,
        deadline=None,
        timezone=None,
        exceptions=["If canceled with no make-up game, resolve 50-50."],
        designated_source="Official league result",
        required_evidence=["Final score including overtime", "Match completion status"],
        task_type="event_result",
    )
    assert list(value.model_dump()) == [
        "event", "resolution_condition", "outcomes", "threshold", "start_time",
        "deadline", "timezone", "exceptions", "designated_source",
        "required_evidence", "task_type",
    ]


def test_outcomes_must_be_distinct():
    try:
        ResolutionSpecification(
            event="Event",
            resolution_condition="Condition",
            outcomes=["Yes", "Yes"],
            task_type="temporal_event",
        )
    except ValueError as exc:
        assert "distinct" in str(exc)
    else:
        raise AssertionError("duplicate outcomes should fail validation")

