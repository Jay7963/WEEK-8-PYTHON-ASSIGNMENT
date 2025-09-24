import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
import re
from collections import Counter
import warnings
import os
warnings.filterwarnings('ignore')

plt.style.use('default')
sns.set_palette("husl")

class CORD19Analyzer:
    
    def __init__(self, sample_size=None, save_plots=True):
        self.sample_size = sample_size
        self.save_plots = save_plots
        self.df = None
        self.df_clean = None
        
    def load_data(self, verbose=True):
        if verbose:
            st.write("📊 Loading CORD-19 metadata...")
        
        try:
            if self.sample_size:
                self.df = pd.read_csv('metadata.csv', nrows=self.sample_size)
                if verbose:
                    st.success(f"✅ Loaded sample of {self.sample_size:,} rows")
            else:
                self.df = pd.read_csv('metadata.csv')
                if verbose:
                    st.success(f"✅ Loaded full dataset: {len(self.df):,} rows")
        except FileNotFoundError:
            if verbose:
                st.error("❌ metadata.csv file not found. Please ensure the CORD-19 dataset is in the current directory.")
            return None
        except Exception as e:
            if verbose:
                st.error(f"❌ Error loading data: {e}")
            return None
        
        return self.df
    
    def basic_exploration(self, verbose=True):
        if self.df is None:
            self.load_data(verbose)
            
        if self.df is None:
            return None
            
        if verbose:
            st.subheader("📋 Dataset Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Rows", f"{len(self.df):,}")
            with col2:
                st.metric("Total Columns", len(self.df.columns))
            with col3:
                st.metric("Memory Usage", f"{self.df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            with col4:
                st.metric("Data Types", f"{len(self.df.dtypes.unique())} types")
            
            # Column information
            st.subheader("📊 Column Information")
            col_info = pd.DataFrame({
                'Column': self.df.columns,
                'Data_Type': self.df.dtypes.astype(str),
                'Non_Null_Count': self.df.count().values,
                'Null_Count': self.df.isnull().sum().values,
                'Null_Percentage': (self.df.isnull().sum() / len(self.df) * 100).round(2).values
            })
            st.dataframe(col_info, width='stretch')
        
        # Missing values analysis
        missing = self.df.isnull().sum()
        missing_pct = (missing / len(self.df)) * 100
        missing_info = pd.DataFrame({
            'Missing_Count': missing,
            'Missing_Percentage': missing_pct
        }).sort_values('Missing_Percentage', ascending=False)
        
        if verbose:
            st.subheader("🔍 Missing Data Analysis")
            st.dataframe(missing_info.head(10), width='stretch')
        
        return missing_info
    
    def clean_data(self, verbose=True):
        """Clean and prepare the data"""
        if self.df is None:
            self.load_data(verbose)
            
        if self.df is None:
            return None
            
        if verbose:
            st.subheader("🧹 Data Cleaning Process")
        
        # Create a copy for cleaning
        self.df_clean = self.df.copy()
        initial_count = len(self.df_clean)
        
        # Convert publish_time to datetime
        if 'publish_time' in self.df_clean.columns:
            self.df_clean['publish_time'] = pd.to_datetime(
                self.df_clean['publish_time'], errors='coerce'
            )
            self.df_clean['year'] = self.df_clean['publish_time'].dt.year
            if verbose:
                st.write("✅ Converted publish_time to datetime and extracted year")
        
        # Filter out papers without titles
        before_title_filter = len(self.df_clean)
        self.df_clean = self.df_clean.dropna(subset=['title'])
        removed_no_title = before_title_filter - len(self.df_clean)
        if verbose and removed_no_title > 0:
            st.write(f"✅ Removed {removed_no_title:,} papers without titles")
        
        # Create abstract word count
        if 'abstract' in self.df_clean.columns:
            self.df_clean['abstract_word_count'] = (
                self.df_clean['abstract'].fillna('').str.split().str.len()
            )
            if verbose:
                st.write("✅ Created abstract word count column")
        
        # Create title word count
        self.df_clean['title_word_count'] = (
            self.df_clean['title'].str.split().str.len()
        )
        if verbose:
            st.write("✅ Created title word count column")
        
        # Filter for reasonable publication years (2000-2024)
        if 'year' in self.df_clean.columns:
            valid_years = (self.df_clean['year'] >= 2000) & (self.df_clean['year'] <= 2024)
            before_year_filter = len(self.df_clean)
            self.df_clean = self.df_clean[valid_years]
            removed_invalid_years = before_year_filter - len(self.df_clean)
            if verbose and removed_invalid_years > 0:
                st.write(f"✅ Filtered to reasonable years (2000-2024): {removed_invalid_years:,} papers removed")
        
        if verbose:
            st.success(f"🎯 Final cleaned dataset: {len(self.df_clean):,} papers")
            
        return self.df_clean
    
    def analyze_publications_by_year(self, year_range=None):
        """Analyze publication trends by year"""
        if self.df_clean is None:
            self.clean_data()
            
        if 'year' not in self.df_clean.columns:
            st.warning("No year data available")
            return None
        
        # Filter by year range if provided
        df_filtered = self.df_clean.copy()
        if year_range:
            df_filtered = df_filtered[
                (df_filtered['year'] >= year_range[0]) & 
                (df_filtered['year'] <= year_range[1])
            ]
            
        year_counts = df_filtered['year'].value_counts().sort_index()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(year_counts.index, year_counts.values, color='skyblue', alpha=0.7)
        ax.set_title('COVID-19 Research Publications by Year', fontsize=16, fontweight='bold')
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel('Number of Publications', fontsize=12)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax.text(bar.get_x() + bar.get_width()/2., height + max(year_counts.values) * 0.01,
                       f'{int(height)}', ha='center', va='bottom', fontsize=10)
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig('publications_by_year.png', dpi=300, bbox_inches='tight')
        
        return fig, year_counts
    
    def analyze_top_journals(self, top_n=15):
        """Analyze top journals publishing COVID-19 research"""
        if self.df_clean is None:
            self.clean_data()
            
        if 'journal' not in self.df_clean.columns:
            st.warning("No journal data available")
            return None
            
        journal_counts = self.df_clean['journal'].value_counts().head(top_n)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(journal_counts)), journal_counts.values, color='lightcoral')
        ax.set_yticks(range(len(journal_counts)))
        ax.set_yticklabels(journal_counts.index)
        ax.set_xlabel('Number of Publications', fontsize=12)
        ax.set_title(f'Top {top_n} Journals Publishing COVID-19 Research', fontsize=16, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + max(journal_counts.values) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{int(width)}', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig('top_journals.png', dpi=300, bbox_inches='tight')
        
        return fig, journal_counts
    
    def analyze_word_frequency(self, top_n=20):
        """Analyze most frequent words in titles"""
        if self.df_clean is None:
            self.clean_data()
            
        # Get all words from titles
        all_words = []
        for title in self.df_clean['title'].fillna(''):
            words = re.findall(r'\b[a-zA-Z]{3,}\b', title.lower())
            all_words.extend(words)
        
        # Remove common stop words
        stop_words = {
            'the', 'and', 'for', 'are', 'with', 'this', 'that', 'from', 
            'they', 'has', 'had', 'but', 'not', 'can', 'will', 'all', 'any',
            'was', 'were', 'been', 'have', 'more', 'than', 'other', 'such',
            'what', 'when', 'where', 'how', 'why', 'who', 'may', 'these',
            'their', 'there', 'then', 'them', 'she', 'her', 'his', 'him'
        }
        
        filtered_words = [word for word in all_words if word not in stop_words]
        word_freq = Counter(filtered_words).most_common(top_n)
        
        if not word_freq:
            st.warning("No word frequency data available")
            return None
        
        words, counts = zip(*word_freq)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        bars = ax.barh(range(len(words)), counts, color='mediumseagreen')
        ax.set_yticks(range(len(words)))
        ax.set_yticklabels(words)
        ax.set_xlabel('Frequency', fontsize=12)
        ax.set_title(f'Top {len(words)} Most Frequent Words in COVID-19 Research Titles', fontsize=16, fontweight='bold')
        ax.invert_yaxis()
        
        # Add value labels
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width + max(counts) * 0.01, bar.get_y() + bar.get_height()/2,
                   f'{int(width)}', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig('word_frequency.png', dpi=300, bbox_inches='tight')
        
        return fig, word_freq
    
    def analyze_sources(self):
        """Analyze distribution of publication sources"""
        if self.df_clean is None:
            self.clean_data()
            
        source_col = None
        for col in ['source_x', 'source', 'database']:
            if col in self.df_clean.columns:
                source_col = col
                break
        
        if source_col is None:
            st.warning("No source column found")
            return None
            
        source_counts = self.df_clean[source_col].value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        wedges, texts, autotexts = ax.pie(source_counts.values, labels=source_counts.index, 
                                          autopct='%1.1f%%', startangle=90)
        ax.set_title('Distribution of COVID-19 Research Papers by Source (Top 10)', fontsize=16, fontweight='bold')
        
        # Improve label readability
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.tight_layout()
        
        if self.save_plots:
            plt.savefig('source_distribution.png', dpi=300, bbox_inches='tight')
        
        return fig, source_counts
    
    def generate_summary_report(self):
        """Generate a comprehensive summary report"""
        if self.df_clean is None:
            self.clean_data()
            
        st.header("📋 Analysis Summary Report")
        
        # Basic statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📊 Dataset Statistics")
            st.write(f"**Total papers analyzed:** {len(self.df_clean):,}")
            
            if 'year' in self.df_clean.columns:
                year_range = self.df_clean['year'].agg(['min', 'max'])
                st.write(f"**Publication year range:** {year_range['min']:.0f} - {year_range['max']:.0f}")
                
                peak_year = self.df_clean['year'].value_counts().index[0]
                peak_count = self.df_clean['year'].value_counts().iloc[0]
                st.write(f"**Peak publication year:** {peak_year:.0f} ({peak_count:,} papers)")
            
            if 'journal' in self.df_clean.columns:
                unique_journals = self.df_clean['journal'].nunique()
                st.write(f"**Unique journals:** {unique_journals:,}")
                if unique_journals > 0:
                    top_journal = self.df_clean['journal'].value_counts().index[0]
                    st.write(f"**Most prolific journal:** {top_journal}")
        
        with col2:
            st.subheader("🔍 Content Analysis")
            
            if 'abstract_word_count' in self.df_clean.columns:
                avg_abstract_length = self.df_clean['abstract_word_count'].mean()
                st.write(f"**Average abstract length:** {avg_abstract_length:.0f} words")
            
            if 'title_word_count' in self.df_clean.columns:
                avg_title_length = self.df_clean['title_word_count'].mean()
                st.write(f"**Average title length:** {avg_title_length:.0f} words")
            
            papers_with_abstracts = self.df_clean['abstract'].notna().sum()
            st.write(f"**Papers with abstracts:** {papers_with_abstracts:,} ({papers_with_abstracts/len(self.df_clean)*100:.1f}%)")
            
            if 'authors' in self.df_clean.columns:
                papers_with_authors = self.df_clean['authors'].notna().sum()
                st.write(f"**Papers with authors:** {papers_with_authors:,}")
        
        # Key insights
        st.subheader("💡 Key Insights")
        insights = [
            "🦠 COVID-19 research saw unprecedented growth during 2020-2021",
            "📚 Research spans multiple disciplines including medicine, public health, and social sciences",
            "🌍 Global collaboration evident in multi-author papers and diverse journal representation",
            "📖 High emphasis on open access publication for rapid knowledge dissemination",
            "🔬 Mix of clinical studies, epidemiological research, and basic science investigations"
        ]
        
        for insight in insights:
            st.write(f"• {insight}")
    
    def run_complete_analysis(self, verbose=True):
        """Run the complete analysis pipeline"""
        if verbose:
            st.header("🔬 CORD-19 Complete Analysis Pipeline")
        
        # Load and explore data
        self.load_data(verbose)
        self.basic_exploration(verbose)
        self.clean_data(verbose)
        
        if self.df_clean is None or len(self.df_clean) == 0:
            st.error("No valid data available for analysis")
            return None
        
        # Generate summary report
        self.generate_summary_report()
        
        return self.df_clean

st.set_page_config(
    page_title="CORD-19 Research Explorer",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: #1E88E5;
    text-align: center;
    margin-bottom: 2rem;
}
.insight-box {
    background-color: #f8f9fa;
    border: 2px solid #e9ecef;
    padding: 1.5rem;
    border-radius: 10px;
    border-left: 5px solid #4CAF50;
    margin: 1rem 0;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}
.insight-box h4 {
    color: #2c3e50;
    margin-bottom: 1rem;
    font-weight: bold;
}
.insight-box ul {
    color: #34495e;
    font-size: 1rem;
    line-height: 1.6;
}
.insight-box li {
    margin-bottom: 0.5rem;
}
.insight-box strong {
    color: #2c3e50;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data_cached(sample_size=None):
    try:
        if sample_size:
            df = pd.read_csv('metadata.csv', nrows=sample_size)
        else:
            df = pd.read_csv('metadata.csv')
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

@st.cache_data
def clean_data_cached(df):
    if df is None:
        return None
    
    df_clean = df.copy()
    
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    df_clean['year'] = df_clean['publish_time'].dt.year
    
    df_clean = df_clean.dropna(subset=['title'])
    
    valid_years = (df_clean['year'] >= 2000) & (df_clean['year'] <= 2024)
    df_clean = df_clean[valid_years]
    
    df_clean['title_word_count'] = df_clean['title'].str.split().str.len()
    df_clean['abstract_word_count'] = df_clean['abstract'].fillna('').str.split().str.len()
    
    return df_clean

def create_year_chart(df, year_range):
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    year_counts = filtered_df['year'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(year_counts.index, year_counts.values, color='skyblue', alpha=0.7)
    ax.set_title('COVID-19 Research Publications by Year', fontsize=16, fontweight='bold')
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Number of Publications', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax.text(bar.get_x() + bar.get_width()/2., height + max(year_counts.values) * 0.01,
                   f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig

def create_journal_chart(df, top_n=15):
    """Create top journals chart"""
    if 'journal' not in df.columns:
        return None
    
    journal_counts = df['journal'].value_counts().head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(journal_counts)), journal_counts.values, color='lightcoral')
    ax.set_yticks(range(len(journal_counts)))
    ax.set_yticklabels(journal_counts.index)
    ax.set_xlabel('Number of Publications', fontsize=12)
    ax.set_title(f'Top {top_n} Journals Publishing COVID-19 Research', fontsize=16, fontweight='bold')
    ax.invert_yaxis()
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + max(journal_counts.values) * 0.01, bar.get_y() + bar.get_height()/2,
               f'{int(width)}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    return fig

def analyze_word_frequency(df, top_n=20):
    """Analyze most frequent words in titles"""
    # Get all words from titles
    all_words = []
    for title in df['title'].fillna(''):
        words = re.findall(r'\b[a-zA-Z]{3,}\b', title.lower())
        all_words.extend(words)
    
    # Remove common stop words
    stop_words = {
        'the', 'and', 'for', 'are', 'with', 'this', 'that', 'from', 
        'they', 'has', 'had', 'but', 'not', 'can', 'will', 'all', 'any',
        'was', 'were', 'been', 'have', 'more', 'than', 'other', 'such',
        'what', 'when', 'where', 'how', 'why', 'who', 'may', 'these'
    }
    
    filtered_words = [word for word in all_words if word not in stop_words]
    word_freq = Counter(filtered_words).most_common(top_n)
    
    return word_freq

def create_word_frequency_chart(word_freq):
    """Create word frequency chart"""
    if not word_freq:
        return None
    
    words, counts = zip(*word_freq)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(range(len(words)), counts, color='mediumseagreen')
    ax.set_yticks(range(len(words)))
    ax.set_yticklabels(words)
    ax.set_xlabel('Frequency', fontsize=12)
    ax.set_title(f'Top {len(words)} Most Frequent Words in COVID-19 Research Titles', fontsize=16, fontweight='bold')
    ax.invert_yaxis()
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + max(counts) * 0.01, bar.get_y() + bar.get_height()/2,
               f'{int(width)}', ha='left', va='center', fontsize=10)
    
    plt.tight_layout()
    return fig

def create_source_chart(df):
    """Create source distribution chart"""
    if 'source_x' not in df.columns:
        return None
    
    source_counts = df['source_x'].value_counts().head(10)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, texts, autotexts = ax.pie(source_counts.values, labels=source_counts.index, 
                                      autopct='%1.1f%%', startangle=90)
    ax.set_title('Distribution of COVID-19 Research Papers by Source (Top 10)', fontsize=16, fontweight='bold')
    
    # Improve label readability
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    plt.tight_layout()
    return fig

def main():
    st.markdown('<h1 class="main-header">🔬 CORD-19 Research Explorer</h1>', unsafe_allow_html=True)
    st.markdown("### Comprehensive Analysis of COVID-19 Research Papers")
    
    st.sidebar.header("📊 Dashboard Controls")
    
    use_sample = st.sidebar.checkbox("Use sample data for faster loading", value=True, key="use_sample_checkbox_main")
    sample_size = None
    if use_sample:
        sample_size = st.sidebar.slider("Sample size", 1000, 100000, 50000, step=1000)
    
    with st.spinner("Loading CORD-19 dataset..."):
        df = load_data_cached(sample_size)
    
    if df is None:
        st.error("Failed to load dataset. Please ensure metadata.csv is in the current directory.")
        return
    
    with st.spinner("Cleaning and preparing data..."):
        df_clean = clean_data_cached(df)
    
    if df_clean is None or len(df_clean) == 0:
        st.error("No valid data found after cleaning.")
        return
    
    st.header("📈 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", f"{len(df_clean):,}")
    
    with col2:
        if 'year' in df_clean.columns:
            year_range = df_clean['year'].agg(['min', 'max'])
            st.metric("Year Range", f"{year_range['min']:.0f}-{year_range['max']:.0f}")
    
    with col3:
        if 'journal' in df_clean.columns:
            unique_journals = df_clean['journal'].nunique()
            st.metric("Unique Journals", f"{unique_journals:,}")
    
    with col4:
        papers_with_abstracts = df_clean['abstract'].notna().sum()
        st.metric("Papers with Abstracts", f"{papers_with_abstracts:,}")
    
    st.markdown("---")
    
    # Interactive filters
    st.header("🎛️ Interactive Analysis")
    
    # Year range filter
    if 'year' in df_clean.columns:
        min_year = int(df_clean['year'].min())
        max_year = int(df_clean['year'].max())
        year_range = st.slider(
            "Select year range for analysis",
            min_year, max_year, (min_year, max_year)
        )
    else:
        year_range = (2000, 2024)
    
    # Analysis tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📅 Publications by Year", "📰 Top Journals", 
                                           "🔤 Word Frequency", "📊 Data Sources", "📋 Raw Data"])
    
    with tab1:
        st.subheader("Publication Trends Over Time")
        if 'year' in df_clean.columns:
            fig_year = create_year_chart(df_clean, year_range)
            st.pyplot(fig_year)
            
            # Show year statistics
            filtered_df = df_clean[(df_clean['year'] >= year_range[0]) & (df_clean['year'] <= year_range[1])]
            year_stats = filtered_df['year'].value_counts().sort_index()
            
            if len(year_stats) > 0:
                peak_year = year_stats.idxmax()
                peak_count = year_stats.max()
                
                # Add regular Streamlit insights first (as fallback)
                st.subheader("📊 Key Insights")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Peak Year", f"{peak_year}", f"{peak_count:,} papers")
                with col2:
                    st.metric("Papers in Range", f"{len(filtered_df):,}")
                with col3:
                    st.metric("Avg per Year", f"{len(filtered_df) / len(year_stats):.0f}")
                
                # Also add HTML styled version
                st.markdown(f"""
                <div class="insight-box">
                <h4>📊 Key Insights:</h4>
                <ul>
                <li><strong>Peak Publication Year:</strong> {peak_year} ({peak_count:,} papers)</li>
                <li><strong>Total Papers in Range:</strong> {len(filtered_df):,}</li>
                <li><strong>Average Papers per Year:</strong> {len(filtered_df) / len(year_stats):.0f}</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.warning("No valid year data available for visualization.")
    
    with tab2:
        st.subheader("Leading Journals in COVID-19 Research")
        top_journals_count = st.selectbox("Number of top journals to display", [10, 15, 20, 25], index=1)
        
        if 'journal' in df_clean.columns:
            fig_journal = create_journal_chart(df_clean, top_journals_count)
            if fig_journal:
                st.pyplot(fig_journal)
                
                # Show journal statistics
                journal_stats = df_clean['journal'].value_counts().head(top_journals_count)
                top_journal = journal_stats.index[0]
                top_count = journal_stats.iloc[0]
                
                # Add regular Streamlit insights first (as fallback)
                st.subheader("📰 Journal Insights")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Most Prolific Journal", f"{top_journal}", f"{top_count:,} papers")
                with col2:
                    st.metric(f"Top {top_journals_count} Coverage", f"{journal_stats.sum()/len(df_clean)*100:.1f}%", f"{journal_stats.sum():,} papers")
                
                # Also add HTML styled version
                st.markdown(f"""
                <div class="insight-box">
                <h4>📰 Journal Insights:</h4>
                <ul>
                <li><strong>Most Prolific Journal:</strong> {top_journal} ({top_count:,} papers)</li>
                <li><strong>Top {top_journals_count} Journals:</strong> {journal_stats.sum():,} papers ({journal_stats.sum()/len(df_clean)*100:.1f}% of total)</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("No journal data available.")
        else:
            st.warning("No journal information available in the dataset.")
    
    with tab3:
        st.subheader("Most Common Words in Research Titles")
        word_count = st.selectbox("Number of top words to display", [15, 20, 25, 30], index=1)
        
        with st.spinner("Analyzing word frequencies..."):
            word_freq = analyze_word_frequency(df_clean, word_count)
        
        if word_freq:
            fig_words = create_word_frequency_chart(word_freq)
            st.pyplot(fig_words)
            
            # Show word insights
            top_word = word_freq[0][0]
            top_count = word_freq[0][1]
            
            st.markdown(f"""
            <div class="insight-box">
            <h4>🔤 Word Analysis Insights:</h4>
            <ul>
            <li><strong>Most Frequent Word:</strong> "{top_word}" (appears {top_count:,} times)</li>
            <li><strong>Analysis includes:</strong> {len(word_freq)} most common words</li>
            <li><strong>Stop words removed:</strong> Common words like 'the', 'and', 'for' are filtered out</li>
            </ul>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("No word frequency data available.")
    
    with tab4:
        st.subheader("Distribution of Research Paper Sources")
        
        if 'source_x' in df_clean.columns:
            fig_source = create_source_chart(df_clean)
            if fig_source:
                st.pyplot(fig_source)
                
                # Show source statistics
                source_stats = df_clean['source_x'].value_counts()
                
                st.markdown(f"""
                <div class="insight-box">
                <h4>📊 Source Distribution:</h4>
                <ul>
                <li><strong>Primary Source:</strong> {source_stats.index[0]} ({source_stats.iloc[0]:,} papers, {source_stats.iloc[0]/len(df_clean)*100:.1f}%)</li>
                <li><strong>Total Sources:</strong> {len(source_stats)} different sources</li>
                <li><strong>Source Diversity:</strong> Research spans multiple databases and repositories</li>
                </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.warning("No source data available for visualization.")
        else:
            st.warning("No source information available in the dataset.")
    
    with tab5:
        st.subheader("Dataset Sample and Statistics")
        
        # Display sample data
        st.write("**Sample of the cleaned dataset:**")
        display_columns = ['title', 'journal', 'year', 'authors']
        available_columns = [col for col in display_columns if col in df_clean.columns]
        
        if available_columns:
            sample_df = df_clean[available_columns].head(10)
            st.dataframe(sample_df, use_container_width=True)
        
        # Dataset statistics
        st.write("**Dataset Statistics:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Missing Data Analysis:**")
            missing_data = df_clean.isnull().sum()
            missing_percent = (missing_data / len(df_clean)) * 100
            missing_df = pd.DataFrame({
                'Column': missing_data.index,
                'Missing_Count': missing_data.values,
                'Missing_Percentage': missing_percent.values
            }).sort_values('Missing_Percentage', ascending=False)
            
            st.dataframe(missing_df.head(10), use_container_width=True)
        
        with col2:
            st.write("**Column Information:**")
            info_df = pd.DataFrame({
                'Column': df_clean.columns,
                'Data_Type': df_clean.dtypes.astype(str),
                'Non_Null_Count': df_clean.count().values
            })
            st.dataframe(info_df, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
    <p>📊 CORD-19 Research Explorer | Built with Streamlit | Data Science Assignment</p>
    <p>Dataset: COVID-19 Open Research Dataset (CORD-19) | Source: Kaggle</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()