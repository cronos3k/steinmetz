from ai_detail_pipeline.glb import is_within_envelope, is_within_unit_box, validate_glb

from .helpers import empty_glb, minimal_triangle_glb


def test_validates_glb_and_extracts_position_bounds() -> None:
    validation = validate_glb(minimal_triangle_glb())

    assert validation.valid
    assert validation.glb_version == 2
    assert validation.bounds is not None
    assert validation.bounds.minimum == (-0.5, -0.5, -0.5)
    assert validation.bounds.maximum == (0.5, 0.5, 0.5)
    assert validation.triangle_count == 1


def test_rejects_invalid_glb() -> None:
    validation = validate_glb(b"not a GLB")

    assert not validation.valid
    assert validation.warnings


def test_rejects_container_without_a_renderable_triangle_mesh() -> None:
    validation = validate_glb(empty_glb())

    assert not validation.valid
    assert "renderable triangle" in " ".join(validation.warnings)


def test_marks_node_transforms_as_unbaked_for_envelope_safety() -> None:
    validation = validate_glb(minimal_triangle_glb(node_translation=(100.0, 0.0, 0.0)))

    assert validation.valid
    assert validation.has_node_transforms
    assert "node transforms" in " ".join(validation.warnings)


def test_rejects_accessor_data_outside_the_declared_embedded_buffer() -> None:
    validation = validate_glb(minimal_triangle_glb(declared_buffer_length=24))

    assert not validation.valid
    assert "bufferView exceeds" in " ".join(validation.warnings)


def test_envelope_comparison_is_conservative() -> None:
    source = validate_glb(minimal_triangle_glb()).bounds
    inside = validate_glb(minimal_triangle_glb((-0.54, -0.5, -0.5), (0.54, 0.5, 0.5))).bounds
    outside = validate_glb(minimal_triangle_glb((-0.61, -0.5, -0.5), (0.61, 0.5, 0.5))).bounds

    assert is_within_envelope(source, inside, 0.1) is True
    assert is_within_envelope(source, outside, 0.1) is False


def test_unit_box_is_independent_of_the_source_surface_bounds() -> None:
    full_selection = validate_glb(minimal_triangle_glb()).bounds
    assert is_within_unit_box(full_selection, 0.05) is True
    assert is_within_unit_box(
        validate_glb(minimal_triangle_glb((-0.56, -0.5, -0.5), (0.56, 0.5, 0.5))).bounds,
        0.05,
    ) is False
