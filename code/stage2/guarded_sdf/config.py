"""Configuration for Guarded-SDF, physical distances in mm."""
# Paper mapping: Stage II - guarded SDF hyperparameters, defaults unchanged (Sec. 3.4; Appendix "Documented hyperparameters and Stage-II method specification"). Upstream file: code/stage2/guarded_sdf/config.py.
from dataclasses import dataclass, field, asdict
import json
import math

@dataclass
class Stage:
    iterations: int = 10
    band_mm: float = 10.
    step_mm: float = 1.
    sigma_mm: float = 2.
    edge_weight: float = .35
    geometry_weight: float = .30

@dataclass
class Config:
    # Spatial domain
    band_mm: float = 20.
    auto_expand_band: bool = True
    max_band_mm: float = 40.
    anchor_band_margin_mm: float = 3.
    band_expand_quantile: float = 1.0  # lower to reduce influence of isolated outlier anchors
    crop: bool = True
    crop_extra_mm: float = 4.
    work_stride: int | list[int] = 2  # scalar: 2-D all axes, 3-D first two axes
    reference_sigma_mm: float = 3.
    intensity_clip: list[float] | None = None  # e.g. [-200,300] for CT
    intensity_normalization: str = "none"  # none, percentile
    intensity_percentiles: list[float] = field(default_factory=lambda:[1.,99.])
    intensity_range: float = 200.
    max_native_crop_voxels: int = 30000000
    # Anchor sampling and orientation
    normal_mode: str = 'auto'  # auto, supplied, initial, pca
    plane_axis: int | None = None
    normal_neighbors: int = 7
    normal_radius_mm: float = 7.
    anchor_tolerance_mm: float = .8
    anchor_center_weight: float = .65
    anchor_weight: float = 1.5
    anchor_update_floor: float = 0.05  # minimum update fraction away from trusted anchors in anchor-only mode
    freeze_unanchored_planes: bool = False  # preserve slices with no trusted contour samples
    min_anchors_per_plane: int = 0  # freeze planes below this anchor count when plane freezing is enabled
    anchor_force_clip_mm: float = 12.
    anchor_neighbors: int = 4
    near_sigma_mm: float = 5.
    support_sigma_mm: float = 20.
    coverage_radius_mm: float = 20.
    coverage_reference: float = .65
    group_balance_exponent: float = .5
    auto_group_mm: float = 0.  # spatial grouping if no groups supplied; 0 disables
    min_anchors: int = 8
    max_anchors: int = 4000
    # Appearance
    profile_radius_mm: float = 8.
    profile_step_mm: float = 2.
    train_radius_mm: float = 8.
    train_step_mm: float = 1.
    region_exclusion_mm: float = 2.
    boundary_positive_mm: float = 1.
    boundary_negative_mm: float = 3.
    intensity_scales_mm: list[float] = field(default_factory=lambda:[1.,2.,4.])
    gradient_normalizer: float = 3.
    logistic_c: float = .3
    logistic_max_iter: int = 200
    ridge_alpha: float = 15.
    robust_regression_mm: float = 2.
    boost_iterations: int = 35
    boost_leaves: int = 15
    boost_min_samples: int = 30
    boost_l2: float = 2.
    use_boost: bool = True
    model_agreement_mm: float = 4.
    ood_z: float = 3.
    prediction_clip_mm: float = 8.
    region_slope_min: float = .4
    region_slope_max: float = 2.5
    max_train_samples: int = 60000
    chunk_size: int = 20000
    max_work_voxels: int = 4000000
    threads: int = 1
    seed: int = 0
    # Dynamics
    mode: str = 'guarded' # guarded, main, enhanced, anchor, region, distance, joint
    stages: list[Stage] = field(default_factory=lambda:[Stage(),Stage(8,6,.6,1.2,.65,.16),Stage(6,3.5,.35,.75,.65,.16)])
    region_weight: float = .55
    distance_weight: float = .65
    force_clip_mm: float = 4.
    edge_clip: float = 2.
    prior_weight: float = .10
    prior_uncertain_weight: float = .20
    prior_clip_mm: float = 6.
    update_smoothing_factor: float = .7
    reliable_floor: float = .25
    model_floor: float = .45
    ood_floor: float = .5
    coverage_floor: float = .45
    update_floor: float = .4
    adaptive_controls: bool = True
    iteration_cap_scale: float = 1.6
    iteration_cap_offset_mm: float = 4.
    iteration_cap_min_mm: float = 6.
    iteration_cap_max_mm: float = 18.
    iteration_far_fraction: float = .55
    anchor_bonus_mm: float = 2.
    fixed_iteration_cap_mm: float = 16.
    # Guarded fusion and cumulative trust region
    fusion_max_weight: float = .65
    fusion_error_start_mm: float = 2.
    fusion_error_span_mm: float = 5.
    fusion_clip_mm: float = 3.
    fusion_agreement_floor: float = .5
    error_quantile: float = .9
    final_cap_scale: float = 1.1
    final_cap_offset_mm: float = 1.5
    final_cap_min_mm: float = 3.
    final_cap_max_mm: float = 14.
    final_far_fraction: float = .6
    final_anchor_bonus_mm: float = 2.
    local_anchor_cap: bool = False  # allow larger cap near high-discrepancy anchors, within maximum
    # Acceptance / cleanup
    backtracking: bool = True
    backtrack_steps: int = 4
    anchor_accept_increase_mm: float = .12
    anchor_accept_q90_increase_mm: float = .35
    stop_update_mm: float = .025
    stop_patience: int = 3
    max_volume_change_fraction: float | None = None
    topology: str = 'none' # none, largest, fill, largest_fill, remove_small
    min_component_mm3: float = 0.  # in 2-D mm²
    topology_respect_cap: bool = True
    return_fields: bool = False

    def validate(self, ndim=None):
        for k,v in vars(self).items():
            if isinstance(v,(int,float)) and not isinstance(v,bool) and not math.isfinite(v):
                raise ValueError(f'{k} must be finite')
        pos=['band_mm','max_band_mm','intensity_range','reference_sigma_mm','normal_radius_mm','near_sigma_mm','support_sigma_mm','coverage_radius_mm','coverage_reference','profile_radius_mm','profile_step_mm','train_radius_mm','train_step_mm','region_exclusion_mm','boundary_negative_mm','gradient_normalizer','logistic_c','ridge_alpha','robust_regression_mm','model_agreement_mm','prediction_clip_mm','region_slope_min','region_slope_max','fusion_error_span_mm','force_clip_mm','prior_clip_mm','final_cap_max_mm','iteration_cap_max_mm','fixed_iteration_cap_mm']
        for k in pos:
            if getattr(self,k)<=0: raise ValueError(f'{k} must be positive')
        for k in ['band_expand_quantile','anchor_center_weight','coverage_reference','reliable_floor','model_floor','ood_floor','coverage_floor','update_floor','iteration_far_fraction','fusion_max_weight','fusion_agreement_floor','error_quantile','final_far_fraction']:
            if not 0<=getattr(self,k)<=1: raise ValueError(f'{k} must be in [0,1]')
        for k in ['auto_group_mm','anchor_band_margin_mm','crop_extra_mm','anchor_tolerance_mm','anchor_weight','boundary_positive_mm','group_balance_exponent','region_weight','distance_weight','prior_weight','prior_uncertain_weight','update_smoothing_factor','fusion_clip_mm','fusion_error_start_mm','final_cap_min_mm','iteration_cap_min_mm','anchor_bonus_mm','final_anchor_bonus_mm','anchor_accept_increase_mm','anchor_accept_q90_increase_mm','stop_update_mm','min_component_mm3','boost_l2','ood_z','edge_clip','anchor_force_clip_mm','iteration_cap_scale','iteration_cap_offset_mm','final_cap_scale','final_cap_offset_mm']:
            if getattr(self,k)<0: raise ValueError(f'{k} must be nonnegative')
        for k in ['normal_neighbors','anchor_neighbors','min_anchors','max_anchors','max_train_samples','chunk_size','max_work_voxels','max_native_crop_voxels','threads','logistic_max_iter','boost_iterations','boost_leaves','boost_min_samples','backtrack_steps','stop_patience']:
            v=getattr(self,k)
            if isinstance(v,bool) or not isinstance(v,int) or v<1: raise ValueError(f'{k} must be positive integer')
        if self.min_anchors>self.max_anchors or self.max_train_samples<4: raise ValueError('invalid sample limits')
        if self.band_mm>self.max_band_mm or self.final_cap_min_mm>self.final_cap_max_mm or self.iteration_cap_min_mm>self.iteration_cap_max_mm or self.region_slope_min>self.region_slope_max: raise ValueError('invalid bounds')
        if not self.anchor_tolerance_mm<self.region_exclusion_mm<=self.train_radius_mm or not self.boundary_positive_mm<self.boundary_negative_mm<=self.train_radius_mm: raise ValueError('training offsets incompatible with noise/labels')
        if len(self.intensity_scales_mm)!=3 or any(not math.isfinite(s) or s<=0 for s in self.intensity_scales_mm): raise ValueError('three positive intensity scales required')
        if self.intensity_clip is not None and (len(self.intensity_clip)!=2 or not all(math.isfinite(v) for v in self.intensity_clip) or self.intensity_clip[0]>=self.intensity_clip[1]): raise ValueError('invalid intensity_clip')
        if self.intensity_normalization not in ('none','percentile'): raise ValueError('invalid intensity_normalization')
        if len(self.intensity_percentiles)!=2 or not 0<=self.intensity_percentiles[0]<self.intensity_percentiles[1]<=100: raise ValueError('invalid intensity_percentiles')
        if self.mode not in ('guarded','main','enhanced','anchor','region','distance','joint'): raise ValueError('invalid mode')
        if self.normal_mode not in ('auto','supplied','initial','pca'): raise ValueError('invalid normal_mode')
        if self.topology not in ('none','largest','fill','largest_fill','remove_small'): raise ValueError('invalid topology')
        if self.topology=='remove_small' and self.min_component_mm3<=0: raise ValueError('remove_small needs a positive size threshold')
        if self.max_volume_change_fraction is not None and (not math.isfinite(self.max_volume_change_fraction) or self.max_volume_change_fraction<0): raise ValueError('invalid volume limit')
        if not self.stages: raise ValueError('at least one stage required')
        for s in self.stages:
            if not isinstance(s,Stage) or not isinstance(s.iterations,int) or s.iterations<1 or any(not math.isfinite(v) or v<=0 for v in [s.band_mm,s.step_mm,s.sigma_mm]) or s.edge_weight<0 or s.geometry_weight<0 or not math.isfinite(s.edge_weight+s.geometry_weight): raise ValueError('invalid stage')
        strides=[self.work_stride] if isinstance(self.work_stride,int) else self.work_stride
        if any(not isinstance(v,int) or isinstance(v,bool) or v<1 for v in strides) or (ndim and not isinstance(self.work_stride,int) and len(strides)!=ndim): raise ValueError('invalid work_stride')
        if self.plane_axis is not None and (not isinstance(self.plane_axis,int) or (ndim and (ndim!=3 or not 0<=self.plane_axis<ndim))): raise ValueError('plane_axis requires a valid 3D axis')
        return self

    @classmethod
    def from_dict(cls,d):
        d=dict(d)
        try:
            if 'stages' in d: d['stages']=[Stage(**x) for x in d['stages']]
            return cls(**d).validate()
        except TypeError as exc:
            raise ValueError(f'invalid configuration: {exc}') from exc

    @classmethod
    def load(cls,path):
        with open(path,encoding='utf-8') as f:return cls.from_dict(json.load(f))

    def to_dict(self):return asdict(self)
