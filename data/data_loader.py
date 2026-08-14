"""fMRI dataset. Reads fMRI data without sliding windows, selecting subjects' data by boundaries; returns the corresponding dataset based on the flag."""

from torch.utils.data import Dataset, DataLoader
import warnings

warnings.filterwarnings('ignore')


class Dataset_fMRI(Dataset):
    def __init__(self, X_data, Y_data,ID_Data,X_data_patch, subject_ID):

        self.X_data = X_data
        self.Y_data = Y_data
        self.ID_Data = ID_Data
        self.X_data_patch=X_data_patch
        self.subject_ID = subject_ID

    def __getitem__(self, index):  # fetch one record by index from the loaded data

        seq_x = self.X_data[index]
        y = self.Y_data[index]
        id_y=self.ID_Data[index]
        if self.X_data_patch is not None:
            seq_x_patch=self.X_data_patch[index]
        else:
            seq_x_patch=seq_x
        subject_id = self.subject_ID[index]
        return seq_x, seq_x_patch,y, id_y,subject_id

    def __len__(self):
        return len(self.X_data)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
   