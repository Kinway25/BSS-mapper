""" Prepare BSS table from jsons (get impedance and power bands from LFPMontage)"""

import argparse
import json
import os
import re

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

# data to extract (from LFPMontage, impedance will be extracted in any case)
SIGNAL_LABELS = ['norm_high_beta','norm_high_beta_by_gamma','norm_low_beta','norm_low_beta_by_gamma']
SIGNAL_BANDS = [[24, 35],[24, 35],[13, 24],[13, 24]]  # in Hz
NORM_BANDS = [[1,101],[35, 101],[1,101],[35, 101]]   # SIGNAL_BANDS can be channel-wise normalized by NORM_BANDS in Hz


# channels that we will investigate, BSS-format (can also add channels)
CHANNELS = ['01','02','03','12','13','23','1A1B','1A1C','1B1C','2A2B','2A2C','2B2C','1A2A','1B2B','1C2C']

CONTACT_COORD_ORDER = ['0','1A','1B','1C','2A','2B','2C','3']

CHANNELS_PERCEPT= ['ZERO_AND_TWO',
 'ONE_A_AND_ONE_B',
 'ONE_B_AND_ONE_C',
 'TWO_A_AND_TWO_C',
 'TWO_B_AND_TWO_C',
 'ONE_A_AND_ONE_C',
 'ZERO_AND_ONE',
 'ONE_B_AND_TWO_B',
 'ONE_AND_TWO',
 'ONE_AND_THREE',
 'ONE_A_AND_TWO_A',
 'ONE_C_AND_TWO_C',
 'TWO_AND_THREE',
 'TWO_A_AND_TWO_B',
 'ZERO_AND_THREE']

CHANNEL_MAP = {
    'ZERO_AND_ONE':'01',
    'ZERO_AND_TWO': '02',
    'ZERO_AND_THREE':'03',
    'ONE_AND_TWO':'12',
    'ONE_AND_THREE':'13',
    'TWO_AND_THREE':'23',
    'ONE_A_AND_ONE_B':'1A1B',
    'ONE_A_AND_ONE_C':'1A1C',
    'ONE_B_AND_ONE_C':'1B1C',
    'TWO_A_AND_TWO_B':'2A2B',
    'TWO_A_AND_TWO_C':'2A2C',
    'TWO_B_AND_TWO_C':'2B2C',
    'ONE_A_AND_TWO_A':'1A2A',
    'ONE_B_AND_TWO_B':'1B2B',
    'ONE_C_AND_TWO_C': '1C2C'
}

PERCEPT_CONTACTS = ['0','1a','1b','1c','2a','2b','2c','3']

PERCEPT_IMPEDANCE_CHANNELS = ['0_1a',
 '0_1b',
 '0_1c',
 '0_2a',
 '0_2b',
 '0_2c',
 '0_3',
 '1a_1b',
 '1a_1c',
 '1a_2a',
 '1a_2b',
 '1a_2c',
 '1a_3',
 '1b_1c',
 '1b_2a',
 '1b_2b',
 '1b_2c',
 '1b_3',
 '1c_2a',
 '1c_2b',
 '1c_2c',
 '1c_3',
 '2a_2b',
 '2a_2c',
 '2a_3',
 '2b_2c',
 '2b_3',
 '2c_3']

IMPEDANCE_CHANNELS_MAP = {
    '0_3':'03',
    '1a_1b': '1A1B',
    '1a_1c': '1A1C',
    '1b_1c': '1B1C',
    '2a_2b': '2A2B',
    '2a_2c': '2A2C',
    '2b_2c': '2B2C',
    '1a_2a': '1A2A',
    '1b_2b': '1B2B',
    '1c_2c': '1C2C'
}

# specific to our center json naming
def extract_fu_number_segment(input_string: str) -> str | None:
    """
    Extracts follow-up dates from a string that starts with "FU", "fu", or "Fu",
    is followed by a number, and ends at the next underscore.

    Args:
        input_string: The string from which to extract the segment.

    Returns:
        The extracted segment as a string if found, otherwise None.
    """
    # The regex pattern:
    # [Ff][Uu]  - Matches "FU", "fu", or "Fu" (case-insensitive)
    # \d+       - Matches one or more digits (the number)
    # [^_]* - Matches any character except an underscore, zero or more times
    # _         - Matches the ending underscore
    # The parentheses create a capturing group for the desired segment.
    pattern = r"([Ff][Uu]\d+[^_]*_)"

    match = re.search(pattern, input_string)

    if match:
        # Return the captured group (the part inside the parentheses)
        return match.group(1)
    else:
        return None

def get_contact_coords(key,contact_coords):
    """Helper function to look up coordinates for a given contact key."""
    if (key == '1' or key == '2') and contact_coords.shape[0] == 8:
        # segmented levels
        idx1 = CONTACT_COORD_ORDER.index(key+'A')
        idx2 = CONTACT_COORD_ORDER.index(key+'B')
        idx3 = CONTACT_COORD_ORDER.index(key+'C')
        return (contact_coords[idx1, :] + contact_coords[idx2, :] + contact_coords[idx3, :]) / 3
    else:
        idx = CONTACT_COORD_ORDER.index(key)
        return contact_coords[idx, :]

def extract_electrode_coords(filepath: str, space: str, hemi_idx: int):
    """
    Loads a MATLAB MAT-file containing electrode reconstruction data and extracts
    the 'coords_mm' field based on the specified coordinate space.
    
    Supports both modern binary (-v7.3 via h5py) and older non-binary (-v7 and below via scipy) formats.

    Args:
        filepath (str): The path to the input MAT-file (e.g., 'sub-BER001_desc-reconstruction.mat').
        space (str): The desired coordinate space. Must be 'native' or 'mni'.
        hemi_idx (int): The hemisphere index, 0 - RH, 1 - LH 

    Returns:
        tuple or None: (coords, marker_head, marker_y, electrode_model) as NumPy arrays/strings,
                       or None if extraction fails.
    """
    if space not in ['native', 'mni']:
        print(f"Error: 'space' argument must be 'native' or 'mni', received '{space}'.")
        return None

    if not os.path.exists(filepath):
        print(f"Error: File not found at path: {filepath}")
        return None

    # Determine if the file is v7.3 (HDF5-based) or an older version
    is_hdf5 = False
    try:
        # Load using scipy with object-style attribute access enabled
        mat_data = loadmat(filepath, squeeze_me=True, struct_as_record=False)
        
        # reco_key = 'reco'
        # if reco_key not in mat_data and :
        #     # MATLAB 5.0 MAT-file case, process further as hdf5
        #     is_hdf5 = True
        
    except NotImplementedError:
        # SciPy throws this explicitly if it detects a -v7.3 file
        is_hdf5 = True
    except Exception as e:
        print(f"Error loading MAT-file via SciPy: {e}")
        return None

    # =========================================================================
    # BRANCH 1: Modern -v7.3 MAT Files (HDF5 / h5py Engine)
    # =========================================================================
    if is_hdf5:
        try:
            data = h5py.File(str(filepath), "r")
        except Exception as e:
            print(f"Error loading HDF5 MAT-file: {e}")
            return None

        reco_key = 'reco' 
        if reco_key not in data:
            print(f"Error: Root variable '{reco_key}' not found in the MAT-file.")
            return None
            
        reco = data[reco_key]
        
        if 'electrode' in reco:
            electrode_reference = reco['electrode']['dbs']
            electrode_group = data[electrode_reference[hemi_idx,0]]
            
            if isinstance(electrode_group, h5py.Dataset):
                print("No electrode on this side")
                return None, None, None, None
            
            ascii_codes = electrode_group['elmodel'][:,0]
        else:
            electrode_reference = reco['props']['elmodel'][hemi_idx,0]
            electrode_group = data[electrode_reference]
            ascii_codes = electrode_group[:,0]
            
        electrode_model = "".join(np.vectorize(chr)(ascii_codes))

        try:
            if space == 'native':
                if 'scrf' in reco:
                    #print("Extracting coordinates from reco.scrf (native space with brain shift correction).")
                    coords_reference = reco['scrf']['coords_mm']
                    coords_group = data[coords_reference[hemi_idx,0]]
                    
                    marker_head_reference = reco['scrf']['markers']['head']
                    marker_head_group = data[marker_head_reference[hemi_idx,0]]
                    
                    marker_y_reference = reco['scrf']['markers']['y']
                    marker_y_group = data[marker_y_reference[hemi_idx,0]]
                    
                    return coords_group, marker_head_group, marker_y_group, electrode_model
                
                elif 'native' in reco:
                    #print("Extracting coordinates from reco.native (native space).")
                    coords_reference = reco['native']['coords_mm']
                    coords_group = data[coords_reference[hemi_idx,0]]
                    
                    marker_head_reference = reco['native']['markers']['head']
                    marker_head_group = data[marker_head_reference[hemi_idx,0]]
                    
                    marker_y_reference = reco['native']['markers']['y']
                    marker_y_group = data[marker_y_reference[hemi_idx,0]]
                    
                    return coords_group, marker_head_group, marker_y_group, electrode_model
                else:
                    print("Error: 'coords_mm' not found in reco.scrf or reco.native.")
                    return None
                    
            elif space == 'mni':
                if 'mni' in reco:
                    #print("Extracting coordinates from reco.mni (MNI space).")
                    coords_reference = reco['mni']['coords_mm']
                    coords_group = data[coords_reference[hemi_idx,0]]
                    
                    marker_head_reference = reco['mni']['markers']['head']
                    marker_head_group = data[marker_head_reference[hemi_idx,0]]
                    
                    marker_y_reference = reco['mni']['markers']['y']
                    marker_y_group = data[marker_y_reference[hemi_idx,0]]
                    
                    return coords_group, marker_head_group, marker_y_group, electrode_model
                else:
                    print("Error: 'coords_mm' not found in reco.mni.")
                    return None
                    
        except Exception as e:
            print(f"An unexpected error occurred during HDF5 data extraction: {e}")
            return None    

    # =========================================================================
    # BRANCH 2: Older Non-Binary MAT Files (-v7 and below / SciPy Engine)
    # =========================================================================
    else:
        reco_key = 'reco'
        if reco_key not in mat_data:
            print(f"Error: Root variable '{reco_key}' not found in the MAT-file.")
            return None
        
        reco = mat_data[reco_key]
        electrode_model = "Unknown"
        
        # Extract electrode model name safely
        if hasattr(reco, 'electrode'):
            try:
                dbs_field = reco.electrode[hemi_idx].dbs
                
                # # Cell arrays become NumPy arrays of object type under squeeze_me=True
                # if isinstance(dbs_field, np.ndarray) and dbs_field.dtype == object:
                #     electrode_group = dbs_field[hemi_idx]
                # else:
                    
                electrode_group = dbs_field
                
                # Check if the hemisphere contains an electrode struct
                if (isinstance(electrode_group, np.ndarray) and electrode_group.size == 0) or not hasattr(electrode_group, 'elmodel'):
                    print("No electrode on this side")
                    return None, None, None, None
                
                elmodel_val = electrode_group.elmodel
                if isinstance(elmodel_val, str):
                    electrode_model = elmodel_val
                elif isinstance(elmodel_val, np.ndarray):
                    if elmodel_val.dtype.kind in 'SU':  # Already parsed as string array
                        electrode_model = "".join(elmodel_val)
                    else:  # Fallback numerical array conversion
                        electrode_model = "".join(chr(int(c)) for c in elmodel_val.flatten())
            except Exception:
                print("No electrode on this side")
                return None, None, None, None
                
        elif hasattr(reco, 'props') and hasattr(reco.props[hemi_idx], 'elmodel'):
            try:
                elmodel_val = reco.props[hemi_idx].elmodel
                if isinstance(elmodel_val, np.ndarray) and elmodel_val.dtype == object:
                    electrode_model = str(elmodel_val[hemi_idx])
                else:
                    electrode_model = str(elmodel_val)
            except Exception:
                pass

        # Extract coordinates and markers based on selected space
        try:
            if space == 'native':
                if hasattr(reco, 'scrf'):
                    #print("Extracting coordinates from reco.scrf (native space with brain shift correction).")
                    space_struct = reco.scrf
                elif hasattr(reco, 'native'):
                    #print("Extracting coordinates from reco.native (native space).")
                    space_struct = reco.native
                else:
                    #print(f"Error: 'coords_mm' not found in reco.scrf or reco.native.")
                    return None
            elif space == 'mni':
                if hasattr(reco, 'mni'):
                    #print("Extracting coordinates from reco.mni (MNI space).")
                    space_struct = reco.mni
                else:
                    #print(f"Error: 'coords_mm' not found in reco.mni.")
                    return None
                
            return space_struct.coords_mm[hemi_idx], space_struct.markers[hemi_idx].head, space_struct.markers[hemi_idx].y, electrode_model

        except Exception as e:
            print(f"An unexpected error occurred during SciPy data extraction: {e}")
            return None


def build_recordings_table(
    jsons_folder: str, leaddbs_dataset_folder: str, space: str
) -> pd.DataFrame:
    """Build the Percept recordings table.

    Args:
        jsons_folder: folder with the Percept JSON exports.
        leaddbs_dataset_folder: Lead-DBS dataset folder containing
            ``sub<ID>/ea_reconstruction.mat`` (classic layout; BIDS recos can be
            copied and renamed).
        space: 'mni' or 'native' (native should be used only for
            "within patient" analyses!).
    """
    if space not in ("native", "mni"):
        raise ValueError(f"space must be 'native' or 'mni', received {space!r}")

    # get all jsons
    jsons = os.listdir(jsons_folder)

    # recordings_Percept  = pd.DataFrame(columns=['ID', 'FU', 'Hemi', 'channel',
    #        'signal'] + ['Artifact_detected']+SIGNAL_LABELS)
    recordings_Percept  = pd.DataFrame(columns=['ID', 'FU', 'Hemi', 'channel', 'C2_X', 'C2_Y', 'C2_Z', 'C1_X', 'C1_Y', 'C1_Z',
          'signal'] + ['Artifact_detected']+SIGNAL_LABELS + ['path2reco'])

    channel_types = []
    gl_counter = 0
    for inx, json_file in enumerate(jsons):
    
        PSD_table_subj_rh = pd.DataFrame(columns=['Frequency']+CHANNELS)
        PSD_table_subj_lh = pd.DataFrame(columns=['Frequency']+CHANNELS)
    
        subj_idx = json_file[4:7]  # specific to our center naming
    
        # load json
        with open(os.path.join(jsons_folder,json_file), 'r') as fp:
            json_data = json.load(fp)
        fp.close()
    
        FU = extract_fu_number_segment(json_file)[:-1]
    
        # get contact coordinates
        reco_filepath = leaddbs_dataset_folder + '/sub' + subj_idx + '/ea_reconstruction.mat'
        if not os.path.isfile(reco_filepath):
            print("Missing reco for sub-", subj_idx)
            continue
    
        contact_coords_rh, marker_head_coords_rh, marker_y_coords_rh, el_type_rh = extract_electrode_coords(reco_filepath, space, 0)
        contact_coords_lh, marker_head_coords_lh, marker_y_coords_lh, el_type_lh = extract_electrode_coords(reco_filepath, space, 1)

        if contact_coords_rh is None:
            print("Missing RH lead for sub-", subj_idx)
    
        if contact_coords_lh is None:
            print("Missing LH lead for sub-", subj_idx)
    

        # add function to compute coordinates of CHANNELS

        subj_list = []
    
        # check if there is Impedance entry
        if 'LFPMontage' in json_data and json_data['LFPMontage']:

        
            n_recordings = len(json_data['LFPMontage'])
            # let's assume that all recordings have the same length?
            #freq_vector = np.zeros((n_recordings,len(json_data['LFPMontage'][0]['LFPFrequency'])))             
            #PSD_vector = np.zeros((n_recordings,len(json_data['LFPMontage'][0]['LFPMagnitude'])))              
            #PSD_artifact = np.zeros(n_recordings)  
        
            channels_checked_rh = []
            channels_checked_lh = []

            for rec_i,recording in enumerate(json_data['LFPMontage']):
            
                last_point_index = recording['Hemisphere'].rfind('.')
                hemi = recording['Hemisphere'][last_point_index+1:]
            
                last_point_index = recording['SensingElectrodes'].rfind('.')
                channel_json =  recording['SensingElectrodes'][last_point_index+1:]
            
                # 1. Parse the channel keys
                chnl = CHANNEL_MAP[channel_json]  # BSS notation
                if chnl in(['1A1B','1A1C','1B1C','2A2B','2A2C','2B2C']):
                    chnl_type = 'WithinLevelSegments' 
                elif chnl in(['1A2A','1B2B','1C2C']):
                    chnl_type = 'AcrossLevelsSegments'
                elif chnl in(['01','23']):
                    chnl_type = 'CylinderSegmentsAdj'
                elif chnl in(['02','13']):
                    chnl_type = 'CylinderSegmentsRem'
                elif chnl in(['12']):
                    chnl_type = 'SegmentsSegments'       
                elif chnl in(['03']):
                    chnl_type = 'CylinderCylinder'                                                      
                else:
                    chnl_type = 'Unknown' 
            
                if len(chnl) == 2:
                    key_i, key_j = chnl[0], chnl[1]
                elif len(chnl) == 4:
                    key_i, key_j = chnl[0:2], chnl[2:]
                else:
                    raise ValueError(f"Channel type '{chnl}' is not recognized.")
            
            
                if hemi == 'Right':
                    hemi_bss = 'right'
                    C1_X, C1_Y, C1_Z = get_contact_coords(key_i, contact_coords_rh)
                    C2_X, C2_Y, C2_Z = get_contact_coords(key_j, contact_coords_rh)
                
                    PSD_table_subj = PSD_table_subj_rh 
                
                    #if not(channel_json in channel_types):
                    #    channel_types.append(channel_json)
                
                    if channel_json in channels_checked_rh:
                        print("repeatative measurement in ", json_file)
                    else:
                        channels_checked_rh.append(CHANNEL_MAP[channel_json])                
                else:
                    hemi_bss = 'left'
                    C1_X, C1_Y, C1_Z = get_contact_coords(key_i, contact_coords_lh)
                    C2_X, C2_Y, C2_Z = get_contact_coords(key_j, contact_coords_lh)
                    PSD_table_subj = PSD_table_subj_lh 
                
                    if channel_json in channels_checked_lh:
                        print("repeatative measurement in ", json_file)
                    else:
                        channels_checked_lh.append(CHANNEL_MAP[channel_json])
            
                last_point_index = recording['ArtifactStatus'].rfind('.')
                artifact_status = recording['ArtifactStatus'][last_point_index+1:]        
            
                #freq_vector[rec_i,:] = recording['LFPFrequency']
                #PSD_vector[rec_i,:] = recording['LFPMagnitude']
            
                scalar_signals = []
                for i,signal_band in enumerate(SIGNAL_LABELS):
                    freqs = np.array(recording['LFPFrequency'])
                    mags = np.array(recording['LFPMagnitude'])
                    mask_signal = (freqs >= SIGNAL_BANDS[i][0]) & (freqs < SIGNAL_BANDS[i][1])
                
                    if NORM_BANDS[i] is not None:
                        mask_norm = (freqs >= NORM_BANDS[i][0]) & (freqs < NORM_BANDS[i][1])
                        norm_power = np.sum(mags[mask_norm])
                    
                        signal_power_norm = np.sum(mags[mask_signal]) / norm_power
                        scalar_signals.append(signal_power_norm)
                    else:
                        scalar_signals.append(np.sum(mags[mask_signal]))
                
                    if artifact_status != 'ARTIFACT_NOT_PRESENT':
                        if artifact_status == '' or artifact_status == ' ':
                            print("artifact status missing")
                            artifact = -1
                        else:
                            artifact = 1
                    else:
                        artifact = 0
                    
                channel_row = {
                    "ID": 'sub'+subj_idx,
                    "FU": FU,
                    "Hemi": hemi,
                    "channel": CHANNEL_MAP[channel_json],
                    "C1_X": C1_X,
                    "C1_Y": C1_Y,
                    "C1_Z": C1_Z,
                    "C2_X": C2_X,
                    "C2_Y": C2_Y,
                    "C2_Z": C2_Z,
                    "MidPoint_X": (C1_X + C2_X)/2.0,   # for "monopolar" mapping
                    "MidPoint_Y": (C1_Y + C2_Y)/2.0,
                    "MidPoint_Z": (C1_Z + C2_Z)/2.0,    
                    "pairType": chnl_type,
                    "signal": scalar_signals[0],   # just to initialize
                    "Artifact_detected": artifact,
                    "TestCurrentMA": "-42.0",    # holder (NaN would be discarded)
                    "ChannelImpedance": -42.0,
                    # electrode reconstruction, e.g. for BrainDeer screenshots
                    "path2reco": os.path.abspath(reco_filepath),
                }
            
                for i,signal_band in enumerate(SIGNAL_LABELS):
                    channel_row[signal_band] = scalar_signals[i]
                
                subj_list.append(channel_row)
            subj_table = pd.DataFrame(subj_list)
            
            #plot_custom_dataframe(PSD_table_subj_rh, 'Frequency', channels_checked_rh, json_file[:7] + '_' + FU + '_RH')
            #plot_custom_dataframe(PSD_table_subj_lh, 'Frequency', channels_checked_lh, json_file[:7] + '_' + FU + '_LH')

            # check if there is Impedance entry
            if 'Impedance' in json_data and json_data['Impedance']:
            
                impedance_table = pd.DataFrame(columns=['ID','FU','Hemi','TestCurrentMA'] + PERCEPT_CONTACTS + PERCEPT_IMPEDANCE_CHANNELS)
                gl_counter = 0
            
                for hemi in json_data['Impedance']['Hemisphere']:
                
                    # check subject
                    impedance_table.loc[gl_counter,'ID'] = 'sub'+subj_idx
                
                    # also extract the follow up date
                    impedance_table.loc[gl_counter,'FU'] = extract_fu_number_segment(json_file)[:-1]
            
                    # and the hemisphere (after not)
                    last_point_index = hemi['Hemisphere'].rfind('.')
                    impedance_table.loc[gl_counter,'Hemi'] = hemi['Hemisphere'][last_point_index+1:]
                
                    impedance_table.loc[gl_counter,'TestCurrentMA'] = str(json_data['Impedance']['TestCurrentMA'])
                
                    # first check monopolar
                    for contact_imp in hemi['SessionImpedance']['Monopolar']:
                        last_underscore_index = contact_imp['Electrode2'].rfind('_')
                        contact_label = contact_imp['Electrode2'][last_underscore_index+1:]
                
                        impedance_table.loc[gl_counter,contact_label] = contact_imp['ResultValue']
                    
                    # then bipolar
                    for contact_imp in hemi['SessionImpedance']['Bipolar']:
                        last_underscore_index = contact_imp['Electrode1'].rfind('_')
                        part_1 = contact_imp['Electrode1'][last_underscore_index+1:]
                    
                        last_underscore_index = contact_imp['Electrode2'].rfind('_')
                        part_2 = contact_imp['Electrode2'][last_underscore_index+1:]
                    
                        channel = part_1 + '_' + part_2
                    
                        impedance_table.loc[gl_counter,channel] = contact_imp['ResultValue']
                    
                    
                        if channel not in IMPEDANCE_CHANNELS_MAP:
                            # not an LFPMontage channel
                            continue
                        else:
                            channel_BSS = IMPEDANCE_CHANNELS_MAP[channel]
                            matched_indices = subj_table[(subj_table['Hemi'] == hemi['Hemisphere'][last_point_index+1:]) & (subj_table['channel'] == channel_BSS)].index
                        
                            subj_table.loc[matched_indices,'TestCurrentMA'] = str(json_data['Impedance']['TestCurrentMA'])
                            subj_table.loc[matched_indices,'ChannelImpedance'] = contact_imp['ResultValue']
                    
                    gl_counter += 1
                
            recordings_Percept = pd.concat([recordings_Percept,subj_table])   

        else:
            print("No impedance in ", json_file)
            continue


    recordings_Percept = recordings_Percept.sort_values('ID')
    recordings_Percept['hemi_ID'] = recordings_Percept.groupby(['ID', 'Hemi']).ngroup()

    return recordings_Percept


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsons_folder", help="folder with the Percept JSON exports")
    parser.add_argument(
        "leaddbs_dataset_folder",
        help="Lead-DBS dataset folder with sub<ID>/ea_reconstruction.mat",
    )
    parser.add_argument("space", choices=["native", "mni"], help="coordinate space")
    parser.add_argument(
        "-o", "--output", required=True, help="path of the output CSV table"
    )
    args = parser.parse_args(argv)

    table = build_recordings_table(
        args.jsons_folder, args.leaddbs_dataset_folder, args.space
    )
    table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
