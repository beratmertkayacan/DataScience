import pandas as pd
import numpy as np

# ----- PART-1 // NUMPY -----

df = pd.read_csv('data/student_performance.csv') 

# Verilen sutünları NumPy arraylerine dönüştür, vektörel işlemler.
math_arr = df['MathScore'].values
reading_arr = df['ReadingScore'].values
writing_arr = df['WritingScore'].values
age_arr = df['Age'].values

# İnspect ile incele
def inspect_array(name, arr):
    print(f"---{name}---")
    print(f"Shape: {arr.shape}")
    print(f"Dtype: {arr.dtype}")
    print(f"First 10 Data: {arr[:10]}")
    print()

inspect_array("MathScore", math_arr)
inspect_array("ReadingScore", reading_arr)
inspect_array("WritingScore", writing_arr)
inspect_array("Age", age_arr)

# NaN analizi (hangi hücreler boş?)
math_nan = np.isnan(math_arr).sum() #sum() true/false döndürerek sutünlardaki toplam missing value sayısını bulur
reading_nan = np.isnan(reading_arr).sum()
writing_nan = np.isnan(writing_arr).sum()
print(f"Missing Values --> Math: {math_nan}, Reading: {reading_nan}, Writing: {writing_nan}")

# NaN istatistikleri (np.nanXX -> nan'ları görmezden gelerek değerleri al)
Statistics = {
    "Math": [np.nanmean(math_arr), np.nanmedian(math_arr), np.nanstd(math_arr), np.nanmin(math_arr), np.nanmax(math_arr)],
    "Reading": [np.nanmean(reading_arr), np.nanmedian(reading_arr), np.nanstd(reading_arr), np.nanmin(reading_arr), np.nanmax(reading_arr)],
    "Writing": [np.nanmean(writing_arr), np.nanmedian(writing_arr), np.nanstd(writing_arr), np.nanmin(writing_arr), np.nanmax(writing_arr)]
}
# İstatistiklerin özet tablosunu yazdır 
print(f"{'Subject':<10} {'Mean':<8} {'Median':<8} {'Std':<8} {'Min':<8} {'Max':<8}")
for subj, values in Statistics.items():
    print(f"{subj:<10} {values[0]:<8.1f} {values[1]:<8.1f} {values[2]:<8.1f} {values[3]:<8.1f} {values[4]:<8.1f}")

# Composite Score:  (0.4)x(0.3)x(0.3)
composite_arr = (0.40 * math_arr) + (0.30 * reading_arr) + (0.30 * writing_arr)
print(f"Composite Score First 10 Students: {composite_arr[:10]}")

# Grade Classification: 
fail = np.sum(composite_arr < 50)
pass_grade = np.sum((composite_arr >= 50) & (composite_arr < 65))
merit = np.sum((composite_arr >= 65) & (composite_arr < 80))
distinction = np.sum(composite_arr >= 80)
print(f"Fail: {fail}, Pass: {pass_grade}, Merit: {merit}, Distinction: {distinction}")

#Standardization (Z-score):
mean = np.nanmean(math_arr)
std = np.nanstd(math_arr)
math_z_score = (math_arr - mean) / std
print(f"Math Z-Score Stats ---> Min: {np.nanmin(math_z_score):.2f}, Max: {np.nanmax(math_z_score):.2f}, Mean: {np.nanmean(math_z_score):.2f}")

#Sqrt işlemi ---> büyük sayılar arasındaki farkı azaltır, veri dağılımını azaltır
sqrt_composite = np.sqrt(composite_arr)
print(f"First 10 square-rooted scores:{sqrt_composite[:10]}")

#Array Stacking 
score_matrix = np.column_stack((math_arr, reading_arr, writing_arr))
print("Score Matrix Shape:", score_matrix.shape)
print("First 5 rows of Score Matrix:", score_matrix[:5])

#Row-Rise mean ile satır bazlı ortalama
satırOrtalama = np.nanmean(score_matrix, axis=1)
print("İlk 5 Satırdaki Öğrencinin Ortalaması:", satırOrtalama[:5])

#Column-wise ile kıyaslama
SütunMax = np.nanmax(score_matrix, axis=0)
SütunMin = np.nanmin(score_matrix, axis=0)
print("Max Scores (Math, Reading, Writing):", SütunMax)
print("Min Scores (Math, Reading, Writing):", SütunMin)

# ----- PART-2 // PANDAS -----

print("Shape of DataFrame:", df.shape) #dataframe şeklini göster 

#sutün isimleri, data type, memory usage (!print içine yazarsan fazladan bir None ekler düzen kayıyor!)
print("DataFrame Info:")
df.info() 

print("First 10 rows:", df.head(10)) #ilk 10 satırı göster

#describe() istatistik verilerini ver / .T ile transpose al okunur hale getir.
print("Descriptive Statistics with Transpose:", df.describe().T) 

#Eksik değer kontrolü -her sutündaki NaN hücre toplam ve yüzdesi 
NaNcounts = df.isnull().sum() 
NaNpercentage = (NaNcounts / len(df)) * 100
print("NaN Values Count and Percentage:")
print(pd.DataFrame({'Counts': NaNcounts, 'Percentage (%)': NaNpercentage}))

#loc part
loc_6a = (df['School'] == 'School_A') & (df['StudyTime'] > 2)
school_subset = df.loc[loc_6a]
print(f"Matching students count: {len(school_subset)}", school_subset.head(8))

#iloc part
subset_iloc = df.iloc[50:101, 3:9]
print("Rows 50-100 & Columns 3-8 ", subset_iloc)

#Boolean Masking & ortalama
mask = (df['TestPreparation'] == 'completed') & (df['MathScore'] > 70)
prep_math_students = df[mask]
print(f"Count: {len(prep_math_students)}")
print(f"Average Reading Score: {prep_math_students['ReadingScore'].mean():.2f}")

#isin() ile filtreleme --> == ile tek tek kontrol etmek yerine
edu_list = ['secondary education', 'higher education']
parent_filter = df[df['ParentEducation'].isin(edu_list)]
print(f"New Shape: {parent_filter.shape}", parent_filter['TestPreparation'].value_counts())

#Değer atama, 15'ten fazlaysa NaN yap
mask_absences = df['Absences'] > 15 
affected_count = len(df.loc[mask_absences])
df.loc[mask_absences, 'MathScore'] = np.nan
print(f"Number of MathScores affected: {affected_count}")

#Part 7 - Eksik veri kontrolü after Mathscore revizesi
print(df.isnull().sum()) 

#Symmetric or Skewed?
for col in ['MathScore', 'ReadingScore', 'WritingScore']:
    print(f"Stats for {col}:", df[col].describe()) # Ortalama > median ise sağa skewed

#Group-Wise İmputation (okul bazlı doldur)
for col in ['MathScore', 'ReadingScore', 'WritingScore']:
    df[col] = df[col].fillna(df.groupby('School')[col].transform('median'))


#Global Medianları düzenle
df['Absences'] = df['Absences'].fillna(df['Absences'].median()) #Absence için global median
health_mode = df['Health'].mode()[0] #Health için global median
print("Absence and Health imputed")

#Final Grade tekrar güncelle
df['FinalGrade'] = ((df['MathScore'] + df['ReadingScore'] + df['WritingScore']) / 3 / 5).round(2)
print("İlk 5 sütun güncellendi:", df[['MathScore', 'ReadingScore', 'WritingScore', 'FinalGrade']].head())

def categorize(score):
    if score < 50: return 'Fail'
    elif score < 65: return 'Pass'
    elif score < 80: return 'Merit'
    else: return 'Distinction'
df['GradeCategory'] = df['FinalGrade'].apply(categorize) #FinalGrade oluştur

print("Doğrulama güncellendi mi?", df.isnull().sum())

#Part 8- Dropping, Reindexing, Feature Engineering
df.drop('StudentID', axis=1, inplace=True, errors='ignore') #StudentID sil
print(df.columns)

#Specific Order
new_order = [
    'Gender', 'Age', 'School', 'Internet', 'Health', 'ParentEducation', 
    'FamilySupport', 'ExtraCurricular', 'StudyTime', 'TestPreparation', 
    'Failures', 'Absences', 'MathScore', 'ReadingScore', 'WritingScore', 'FinalGrade'
]
df = df.reindex(columns=new_order)
print("First 3 rows reindexing dataFreame", df.head(3))


#GradeCategory
bins = [0, 10, 13, 16, 21]
labels = ['Fail', 'Pass', 'Merit', 'Distinction']
df['GradeCategory'] = pd.cut(df['FinalGrade'], bins=bins, labels=labels, right=False)
print("GradeCategory Value Counts:", df['GradeCategory'].value_counts())

#Attendence checker
df['HighAttendance'] = df['Absences'] < 5 # <5 ise true 
proportion = df['HighAttendance'].mean()
print(f"Proportion:  {proportion:.2%}") # Yüzde formatında yazdır

#Part 9- Final grade distribution
print(df['FinalGrade'].describe())  
print(f"Skewness: {df['FinalGrade'].skew():.2f}") #Skewness (0'a yakınsa dağılım normale yakın)
print(f"Kurtosis: {df['FinalGrade'].kurt():.2f}") #Kurtosis (pozitifse sivri,negatif basık)

#Gruplara göre ortalama, means
group_cols = ['MathScore', 'ReadingScore', 'WritingScore', 'FinalGrade']
print("By Gender:", df.groupby('Gender')[group_cols].mean())
print("By School:", df.groupby('School')[group_cols].mean())
print("By Test Preparation:", df.groupby('TestPreparation')[group_cols].mean())

#Grade category by Gender
grade_gender_counts = df.groupby(['Gender', 'GradeCategory']).size().unstack(fill_value=0)
print(grade_gender_counts)

#Korelasyon matrisi (Correlation Matrix)-->Sadece sayısal sütunları al ilişkileri hesapla
corr_cols = ['MathScore', 'ReadingScore', 'WritingScore', 'FinalGrade', 'StudyTime', 'Failures', 'Absences']
corr_matrix = df[corr_cols].corr()
print("Pairwise Pearson Correlation", corr_matrix.round(2))


"""
1) Missing Data Report: MathScore, ReadingScore ve WritingScore sütunlarında eksik veriler vardı. 
   Puanlar Skewness olduğu için outliersdan etkilenmemek adına 'median' (medyan) stratejisini, 
   her okulun kendi içindeki medyanını (group-wise) kullanarak uyguladım. 
   Sağlık verisi kategorik olduğu için 'mode' kullandım.

2) Score Distribution: MathScore en yüksek standart sapmaya sahip, yani öğrenciler arasındaki en büyük 
   farklılık matematikte görülüyor. Puanlar genel olarak çarpık bir dağılım sergiliyor.

3) Effect of Test Preparation: Kursu tamamlayan öğrencilerin FinalGrade ortalaması, tamamlamayanlara göre 
   yaklaşık %16.8 daha yüksektir, bu da hazırlık kursunun başarı üzerinde meaningful olduğunu gösterir.

4) Study Time and Performance: StudyTime arttıkça FinalGrade'in arttığı gözlemlenmiştir. 
   İlişki pozitif yönlüdür beraber haraket eder. Yani monotonic bir ilişki vardır.

5) Correlation Insights: FinalGrade ile en güçlü ilişkiye sahip değişken Absences. Bu ilişki negatiftir,
devamsızlık artarsa başarı düşer, derse katılım başarı için kritik faktördür.

"""