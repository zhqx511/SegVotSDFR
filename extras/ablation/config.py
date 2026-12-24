"""Explicit modality presets, not per-case GT tuning."""
from dataclasses import dataclass,asdict,fields
from pathlib import Path
import json,math
@dataclass
class Config:
    modality:str='CT'
    spatial_mode:str='legacy' # legacy, auto, 2.5d, 3d
    plane_axis:int|None=None
    ct_clip:list|None=None
    normalization:str='none' # none, robust, zscore
    percentiles:tuple=(.5,99.5)
    roi_mm:float=24.
    n4:bool=False
    graph_sigma_mode:str='fixed'
    graph_sigma:float=30.
    graph_sigma_quantile:float=75.
    graph_sigma_floor:float=.15
    relative_profiles:bool=False
    near_mm:float=2.
    train_band_mm:float=12.
    optimization_band_mm:float=20.
    axial_step_mm:float=20.
    axial_train_mm:float=25.
    axial_sigma_mm:float=15.
    axial_support_mm:float=35.
    local_radius_mm:float=30.
    local_centers:int=12
    shell_sigma_mm:float=8.
    anchor_sigma_mm:float=1.5
    main_rounds:int=5
    residual_clip_mm:float=4.
    cumulative_cap_mm:float=12.
    main_image_weight:float=2.
    aux_image_weight:float=3.
    prior_weights:tuple=(0.,.5,.5)
    aux_appearance:str='physical30'
    edge_strength:float=2.
    arbitration_penalty:float=.25
    graph_smoothness:float=1.
    min_boundary_positive:int=40
    min_boundary_cv:float|None=None
    min_region_cv:float|None=None
    selection:str='fixed' # fixed or proxy
    proxy_edit_penalty:float=.15
    max_edit_fraction:float=.35
    max_crop_voxels:int=16000000
    max_graph_voxels:int=1500000
    max_training_per_class:int=60000
    sample_seed:int=1701
    threads:int=2
    save_fields:bool=False
    def __post_init__(self):
        if self.ct_clip is None:self.ct_clip=[-200.,300.]
    def validate(self):
        if self.modality not in ('CT','MRI'):raise ValueError('modality must be CT or MRI')
        if self.spatial_mode not in ('legacy','auto','2.5d','3d'):raise ValueError('Invalid spatial_mode')
        if self.plane_axis not in (None,0,1,2):raise ValueError('Invalid plane_axis')
        if self.normalization not in ('none','robust','zscore'):raise ValueError('Invalid normalization')
        if self.graph_sigma_mode not in ('fixed','adaptive'):raise ValueError('Invalid graph_sigma_mode')
        if self.selection not in ('fixed','proxy') or self.aux_appearance not in ('physical30','blend','shellblend'):raise ValueError('Invalid selection/aux appearance')
        if self.modality=='CT' and self.n4:raise ValueError('N4 only for MRI')
        if not 0<=self.percentiles[0]<self.percentiles[1]<=100:raise ValueError('Invalid percentiles')
        if not self.ct_clip[0]<self.ct_clip[1]:raise ValueError('Invalid CT clipping range')
        for f in fields(self):
            v=getattr(self,f.name)
            if isinstance(v,(float,int)) and not isinstance(v,bool) and not math.isfinite(v):raise ValueError(f'Invalid {f.name}')
        for name in ('roi_mm','graph_sigma','graph_sigma_floor','near_mm','train_band_mm','optimization_band_mm','axial_step_mm','axial_train_mm','axial_sigma_mm','axial_support_mm','local_radius_mm','shell_sigma_mm','anchor_sigma_mm','residual_clip_mm','cumulative_cap_mm','graph_smoothness'):
            if getattr(self,name)<=0:raise ValueError(f'{name} must be positive')
        for name in ('main_rounds','local_centers','min_boundary_positive','max_crop_voxels','max_graph_voxels','max_training_per_class','threads'):
            if not isinstance(getattr(self,name),int) or getattr(self,name)<1:raise ValueError(f'Invalid {name}')
        if self.max_training_per_class<20 or not 0<self.graph_sigma_quantile<=100 or not 0<=self.max_edit_fraction<=1:raise ValueError('Invalid sampling/risk parameter')
        if len(self.prior_weights)!=3 or min(self.prior_weights)<0 or abs(sum(self.prior_weights)-1)>1e-6:raise ValueError('prior_weights must sum to 1')
        if not 0<=self.edge_strength<=4 or min(self.main_image_weight,self.aux_image_weight,self.arbitration_penalty,self.proxy_edit_penalty)<0:raise ValueError('Invalid energy weight')
        for v in (self.min_boundary_cv,self.min_region_cv):
            if v is not None and not .5<=v<=1:raise ValueError('CV threshold must be within [.5,1]')
        return self
    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text())).validate()
    def to_dict(self):return asdict(self)
