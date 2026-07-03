import pandas as pd

from bt.plot_ws_state_action import collect_dimension_pairs, choose_x_values


def test_collect_dimension_pairs_matches_state_and_action_columns_by_index() -> None:
    df = pd.DataFrame(
        {
            "chunk_offset": [0, 1],
            "state_0": [1.0, 2.0],
            "state_2": [3.0, 4.0],
            "action_0": [1.5, 2.5],
            "action_1": [9.0, 10.0],
            "action_2": [3.5, 4.5],
        }
    )

    pairs = collect_dimension_pairs(df)

    assert [pair.index for pair in pairs] == [0, 1, 2]
    assert [(pair.state_col, pair.action_col) for pair in pairs] == [
        ("state_0", "action_0"),
        (None, "action_1"),
        ("state_2", "action_2"),
    ]


def test_choose_x_values_uses_chunk_offset_for_single_request() -> None:
    df = pd.DataFrame(
        {
            "request_id": [3, 3, 3],
            "chunk_offset": [5, 6, 7],
        }
    )

    x_values, label = choose_x_values(df)

    assert x_values.tolist() == [5, 6, 7]
    assert label == "chunk_offset"


def test_choose_x_values_uses_row_index_for_multiple_requests() -> None:
    df = pd.DataFrame(
        {
            "request_id": [3, 4, 4],
            "chunk_offset": [0, 0, 1],
        }
    )

    x_values, label = choose_x_values(df)

    assert x_values.tolist() == [0, 1, 2]
    assert label == "row"
